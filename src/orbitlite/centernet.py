"""Target encoding, loss and decoding for the CenterNet-style heads.

Encoding follows TTFNet's elliptical Gaussian (sigma proportional to box
width/height) rather than CenterNet's IoU-derived radius: it is vectorisable
and handles the very elongated boxes (rocket bodies, solar arrays) better.

Decoding is implemented twice with identical semantics: in torch (fast
evaluation during training) and in numpy (post-processing for ONNX / TensorRT
outputs, where no torch is available on the target).
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn.functional as F

from .model import STRIDE

GAUSS_ALPHA = 0.54
MIN_SIGMA = 0.5


def pad_targets(boxes: list[np.ndarray], labels: list[np.ndarray]) -> np.ndarray:
    """Pack per-image boxes into (N, max_obj, 5) [x1,y1,x2,y2,cls], cls=-1 for padding."""
    m = max(1, max((len(b) for b in boxes), default=1))
    out = np.full((len(boxes), m, 5), -1, np.float32)
    for i, (b, lab) in enumerate(zip(boxes, labels)):
        if len(b):
            out[i, : len(b), :4] = b
            out[i, : len(b), 4] = lab
    return out


def encode(targets: torch.Tensor, num_classes: int, out_hw: tuple[int, int]) -> dict[str, torch.Tensor]:
    """targets: (B, M, 5) padded tensor in input-pixel coordinates."""
    B = targets.shape[0]
    H, W = out_hw
    dev = targets.device
    valid = targets[..., 4] >= 0
    b_idx, _ = torch.nonzero(valid, as_tuple=True)
    t = targets[valid]  # (K, 5)
    hm = torch.zeros(B * num_classes, H * W, device=dev)
    wh = torch.zeros(B, 2, H, W, device=dev)
    off = torch.zeros(B, 2, H, W, device=dev)
    mask = torch.zeros(B, H, W, device=dev)
    if t.shape[0] == 0:
        return {"hm": hm.view(B, num_classes, H, W), "wh": wh, "off": off, "mask": mask}
    cls = t[:, 4].long()
    cx = (t[:, 0] + t[:, 2]) / 2 / STRIDE
    cy = (t[:, 1] + t[:, 3]) / 2 / STRIDE
    w = (t[:, 2] - t[:, 0]) / STRIDE
    h = (t[:, 3] - t[:, 1]) / STRIDE
    ix = cx.floor().clamp(0, W - 1)
    iy = cy.floor().clamp(0, H - 1)
    sx = (GAUSS_ALPHA * w / 6).clamp(min=MIN_SIGMA)
    sy = (GAUSS_ALPHA * h / 6).clamp(min=MIN_SIGMA)
    gy, gx = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    g = torch.exp(
        -(
            (gx[None] - ix[:, None, None]) ** 2 / (2 * sx[:, None, None] ** 2)
            + (gy[None] - iy[:, None, None]) ** 2 / (2 * sy[:, None, None] ** 2)
        )
    )
    with warnings.catch_warnings():  # index_reduce is flagged "beta" on some backends
        warnings.simplefilter("ignore")
        hm.index_reduce_(0, b_idx * num_classes + cls, g.view(-1, H * W), "amax", include_self=True)
    iyl, ixl = iy.long(), ix.long()
    wh[b_idx, :, iyl, ixl] = torch.stack([w, h], 1)
    off[b_idx, :, iyl, ixl] = torch.stack([cx - ix, cy - iy], 1)
    mask[b_idx, iyl, ixl] = 1.0
    return {"hm": hm.view(B, num_classes, H, W), "wh": wh, "off": off, "mask": mask}


def focal_loss(logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """CenterNet's penalty-reduced pixel-wise focal loss, computed from logits."""
    pos = gt.eq(1).float()
    neg_w = torch.pow(1 - gt, 4)
    logp = F.logsigmoid(logits)
    log1mp = F.logsigmoid(-logits)
    p = torch.sigmoid(logits)
    pos_loss = (torch.pow(1 - p, 2) * logp * pos).sum()
    neg_loss = (torch.pow(p, 2) * log1mp * neg_w * (1 - pos)).sum()
    n = pos.sum().clamp(min=1)
    return -(pos_loss + neg_loss) / n


def compute_loss(
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    targets: torch.Tensor,
    wh_weight: float = 0.1,
    off_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    hm_logits, wh, off = outputs
    enc = encode(targets, hm_logits.shape[1], hm_logits.shape[-2:])
    l_hm = focal_loss(hm_logits, enc["hm"])
    m = enc["mask"].unsqueeze(1)
    n = m.sum().clamp(min=1)
    l_wh = (F.l1_loss(wh, enc["wh"], reduction="none") * m).sum() / n
    l_off = (F.l1_loss(off, enc["off"], reduction="none") * m).sum() / n
    loss = l_hm + wh_weight * l_wh + off_weight * l_off
    return loss, {"hm": float(l_hm.detach()), "wh": float(l_wh.detach()), "off": float(l_off.detach())}


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #


def decode_torch(
    heat: torch.Tensor, wh: torch.Tensor, off: torch.Tensor, k: int = 100, score_thr: float = 0.01
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """heat: (B, C, H, W) *probabilities*. Returns per image (boxes xyxy, scores, labels)."""
    B, C, H, W = heat.shape
    peaks = F.max_pool2d(heat, 3, 1, 1)
    heat = heat * (peaks == heat)
    scores, idx = heat.view(B, -1).topk(min(k, C * H * W))
    cls = idx // (H * W)
    pix = idx % (H * W)
    ys, xs = (pix // W), (pix % W)
    bi = torch.arange(B, device=heat.device)[:, None]
    w = wh[bi, 0, ys, xs]
    h = wh[bi, 1, ys, xs]
    cx = xs.float() + off[bi, 0, ys, xs]
    cy = ys.float() + off[bi, 1, ys, xs]
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1) * STRIDE
    out = []
    boxes, scores, cls = boxes.cpu().numpy(), scores.cpu().numpy(), cls.cpu().numpy()
    for i in range(B):
        keep = scores[i] > score_thr
        out.append(
            (boxes[i][keep].astype(np.float32), scores[i][keep].astype(np.float32), cls[i][keep].astype(np.int64))
        )
    return out


def _maxpool3x3(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=-np.inf)
    H, W = x.shape[1:]
    out = p[:, 0:H, 0:W]
    for dy in range(3):
        for dx in range(3):
            out = np.maximum(out, p[:, dy : dy + H, dx : dx + W])
    return out


def decode_numpy(
    heat: np.ndarray, wh: np.ndarray, off: np.ndarray, k: int = 100, score_thr: float = 0.01
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single image: heat (C, H, W) probabilities, wh/off (2, H, W)."""
    _C, H, W = heat.shape
    heat = np.where(_maxpool3x3(heat) == heat, heat, 0.0).reshape(-1)
    k = min(k, heat.size)
    idx = np.argpartition(-heat, k - 1)[:k]
    idx = idx[np.argsort(-heat[idx], kind="stable")]
    scores = heat[idx]
    keep = scores > score_thr
    idx, scores = idx[keep], scores[keep]
    cls = idx // (H * W)
    pix = idx % (H * W)
    ys, xs = pix // W, pix % W
    w, h = wh[0, ys, xs], wh[1, ys, xs]
    cx = xs + off[0, ys, xs]
    cy = ys + off[1, ys, xs]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1) * STRIDE
    return boxes.astype(np.float32).reshape(-1, 4), scores.astype(np.float32), cls.astype(np.int64)
