"""Quantisation-aware fine-tuning (QAT) that targets onnxruntime's INT8 scheme.

The BN-folded model is fine-tuned with fake quantisation that mimics what
``quantize.py`` produces: per-output-channel symmetric INT8 weights and
per-tensor asymmetric UINT8 activations at every Conv input (straight-through
estimator for the rounding). Afterwards the fake-quant wrappers are removed,
the float weights are exported, and the regular onnxruntime static
quantisation is applied: the weights have learned to sit well on the INT8
grid, and calibration recovers activation ranges close to the ones seen in
training. The output is the same QDQ format as the PTQ models, so the
deployment path does not change.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from .model import OrbitNet, fuse_for_inference


def _fake_quant(x: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    q = torch.clamp(torch.round(x / scale) + zero, lo, hi)
    return x + ((q - zero) * scale - x).detach()  # straight-through estimator


class FakeQuantConv(nn.Module):
    def __init__(self, conv: nn.Conv2d, momentum: float = 0.01):
        super().__init__()
        self.conv = conv
        self.momentum = momentum
        self.register_buffer("amin", torch.tensor(0.0))
        self.register_buffer("amax", torch.tensor(0.0))
        self.register_buffer("initialised", torch.tensor(False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                lo, hi = x.min().clamp(max=0), x.max().clamp(min=0)  # range must contain 0
                if not bool(self.initialised):
                    self.amin.copy_(lo)
                    self.amax.copy_(hi)
                    self.initialised.fill_(True)
                else:
                    self.amin.lerp_(lo, self.momentum)
                    self.amax.lerp_(hi, self.momentum)
        scale = ((self.amax - self.amin) / 255.0).clamp(min=1e-8)
        zero = torch.round(-self.amin / scale).clamp(0, 255)
        x = _fake_quant(x, scale, zero, 0, 255)
        w = self.conv.weight
        ws = (w.detach().abs().amax(dim=(1, 2, 3), keepdim=True) / 127.0).clamp(min=1e-8)
        w = _fake_quant(w, ws, torch.zeros_like(ws), -127, 127)
        c = self.conv
        return F.conv2d(x, w, c.bias, c.stride, c.padding, c.dilation, c.groups)


def _swap(module: nn.Module, fn) -> None:
    for name, child in module.named_children():
        new = fn(child)
        if new is not None:
            setattr(module, name, new)
        else:
            _swap(child, fn)


def prepare_qat(model: OrbitNet) -> OrbitNet:
    """BN-folded copy of `model` with every Conv wrapped in fake quantisation."""
    m = fuse_for_inference(model)
    _swap(m, lambda c: FakeQuantConv(c) if isinstance(c, nn.Conv2d) else None)
    return m


def strip_qat(model: OrbitNet) -> OrbitNet:
    m = copy.deepcopy(model).cpu().eval()
    _swap(m, lambda c: c.conv if isinstance(c, FakeQuantConv) else None)
    return m
