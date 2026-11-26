"""A compact anchor-free single-stage detector (CenterNet-style).

Backbone: MobileNetV2-like inverted residual blocks (ReLU, depthwise 3x3),
down to stride 16. Neck: a two-level top-down FPN merge back to stride 4.
Heads (all at stride 4):

* ``heatmap`` -- one channel per class, per-cell object-centre score (logits)
* ``wh``      -- box width/height, in output-stride units
* ``offset``  -- sub-cell centre offset in [0, 1)

Choices aimed at deployment: only Conv / BN / ReLU / Add / nearest Resize
(trivially fusable and quantisable), no anchors, no NMS (a 3x3 max-pool peak
pick replaces it), fully convolutional (any input size divisible by 16).
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from . import NUM_CLASSES

STRIDE = 4


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, groups: int = 1, act: bool = True):
        layers: list[nn.Module] = [
            nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, expand: int):
        super().__init__()
        mid = cin * expand
        self.use_res = stride == 1 and cin == cout
        self.block = nn.Sequential(
            ConvBNReLU(cin, mid, 1),
            ConvBNReLU(mid, mid, 3, stride, groups=mid),
            ConvBNReLU(mid, cout, 1, act=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        return x + y if self.use_res else y


def _c(ch: int, width: float) -> int:
    return max(8, round(ch * width / 8) * 8)


class Head(nn.Sequential):
    def __init__(self, cin: int, cout: int, bias_init: float = 0.0):
        super().__init__(ConvBNReLU(cin, cin, 3), nn.Conv2d(cin, cout, 1))
        nn.init.constant_(self[1].bias, bias_init)


class OrbitNet(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, width: float = 1.0, neck: int = 64):
        super().__init__()
        c1, c2, c3, c4 = (_c(c, width) for c in (16, 24, 40, 80))
        neck = _c(neck, width)
        self.num_classes = num_classes
        self.width = width
        self.stem = ConvBNReLU(1, c1, 3, 2)  # /2
        self.s4 = nn.Sequential(InvertedResidual(c1, c2, 2, 3), InvertedResidual(c2, c2, 1, 3))  # /4
        self.s8 = nn.Sequential(InvertedResidual(c2, c3, 2, 3), InvertedResidual(c3, c3, 1, 3))  # /8
        self.s16 = nn.Sequential(InvertedResidual(c3, c4, 2, 4), InvertedResidual(c4, c4, 1, 4),
                                 InvertedResidual(c4, c4, 1, 4))  # /16
        self.lat16 = ConvBNReLU(c4, neck, 1)
        self.lat8 = ConvBNReLU(c3, neck, 1)
        self.lat4 = ConvBNReLU(c2, neck, 1)
        self.smooth8 = ConvBNReLU(neck, neck, 3)
        self.smooth4 = ConvBNReLU(neck, neck, 3)
        prior = 0.05
        self.hm = Head(neck, num_classes, -math.log((1 - prior) / prior))
        self.wh = Head(neck, 2)
        self.off = Head(neck, 2)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        f4 = self.s4(self.stem(x))
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        p = self.lat16(f16)
        p = self.smooth8(F.interpolate(p, scale_factor=2.0, mode="nearest") + self.lat8(f8))
        p = self.smooth4(F.interpolate(p, scale_factor=2.0, mode="nearest") + self.lat4(f4))
        return p

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B, 1, H, W) float in [0, 1]. Returns raw (logits, wh, offset)."""
        p = self.features(x)
        return self.hm(p), self.wh(p), self.off(p)


class DeployModel(nn.Module):
    """What gets exported: sigmoid applied, peak-picking left to post-processing."""

    def __init__(self, model: OrbitNet):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hm, wh, off = self.model(x)
        return torch.sigmoid(hm), wh, off


def fuse_for_inference(model: OrbitNet) -> OrbitNet:
    """Return an eval-mode copy with every Conv+BN pair folded into one Conv."""
    m = copy.deepcopy(model).eval()

    def _fuse(mod: nn.Module) -> None:
        for name, child in mod.named_children():
            if isinstance(child, ConvBNReLU):
                conv, bn = child[0], child[1]
                fused = torch.nn.utils.fusion.fuse_conv_bn_eval(conv, bn)
                fused.bias.requires_grad_(True)  # trainable after folding (QAT fine-tunes it)
                rest = list(child)[2:]
                setattr(mod, name, nn.Sequential(fused, *rest))
            else:
                _fuse(child)

    _fuse(m)
    return m


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(width: float = 1.0, num_classes: int = NUM_CLASSES) -> OrbitNet:
    return OrbitNet(num_classes=num_classes, width=width)
