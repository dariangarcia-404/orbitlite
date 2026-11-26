"""Training and evaluation loops (PyTorch; MPS / CUDA / CPU)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import NUM_CLASSES
from .centernet import compute_loss, decode_torch, pad_targets
from .data import Dataset
from .metrics import evaluate, evaluate_coco_range
from .model import OrbitNet, build_model


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    steps: int = 6000
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup: int = 200
    width: float = 1.0
    seed: int = 0
    device: str = "auto"
    log_every: int = 200
    augment: bool = True
    replay_fraction: float = 0.5


# --------------------------------------------------------------------------- #
# Augmentation (on-device, batched)
# --------------------------------------------------------------------------- #


def _dihedral_affines() -> tuple[torch.Tensor, torch.Tensor]:
    """The 8 dihedral transforms as affine maps on continuous (x, y) coordinates.

    Transform c = rot90 (counter-clockwise in array view) applied c % 4 times,
    followed by a horizontal flip if c >= 4. With image side S:
    rot90: (x, y) -> (y, S - x);  hflip: (x, y) -> (S - x, y).
    Returns A (8, 2, 2) and t (8, 2) such that p' = A p + t * S.
    """
    A, T = [], []
    for c in range(8):
        a, t = torch.eye(2), torch.zeros(2)
        for _ in range(c % 4):
            a = torch.tensor([[0.0, 1.0], [-1.0, 0.0]]) @ a
            t = torch.tensor([[0.0, 1.0], [-1.0, 0.0]]) @ t + torch.tensor([0.0, 1.0])
        if c >= 4:
            a = torch.tensor([[-1.0, 0.0], [0.0, 1.0]]) @ a
            t = torch.tensor([[-1.0, 0.0], [0.0, 1.0]]) @ t + torch.tensor([1.0, 0.0])
        A.append(a)
        T.append(t)
    return torch.stack(A), torch.stack(T)


def _dihedral_perms(h: int, w: int) -> torch.Tensor:
    """(8, H*W) gather indices: out.flat[p] = in.flat[perm[c, p]] for transform c."""
    base = torch.arange(h * w).view(1, 1, h, w)
    perms = []
    for c in range(8):
        x = torch.rot90(base, c % 4, dims=(2, 3))
        if c >= 4:
            x = torch.flip(x, dims=(3,))
        perms.append(x.flatten())
    return torch.stack(perms)


_AUG_CACHE: dict = {}


def dihedral(img: torch.Tensor, tgt: torch.Tensor, choice: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample dihedral transform. img (B,1,S,S), tgt (B,M,5), choice (B,) in [0, 8).

    Space imagery has no canonical "up", so all 8 transforms are label-preserving.
    """
    _B, _, H, W = img.shape
    assert H == W, "dihedral augmentation needs square images"
    key = (H, img.device)
    if key not in _AUG_CACHE:
        A, T = _dihedral_affines()
        _AUG_CACHE[key] = (_dihedral_perms(H, W).to(img.device), A.to(img.device), T.to(img.device))
    perms, A, T = _AUG_CACHE[key]
    out = img.flatten(1).gather(1, perms[choice]).view_as(img)
    a, t = A[choice][:, None], T[choice][:, None] * H  # (B,1,2,2), (B,1,2)
    p1 = (a @ tgt[..., 0:2, None]).squeeze(-1) + t
    p2 = (a @ tgt[..., 2:4, None]).squeeze(-1) + t
    boxes = torch.cat([torch.minimum(p1, p2), torch.maximum(p1, p2)], -1)
    valid = tgt[..., 4:5] >= 0
    boxes = torch.where(valid, boxes, tgt[..., :4])
    return out, torch.cat([boxes, tgt[..., 4:5]], -1)


def augment(img: torch.Tensor, tgt: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """img (B,1,H,W) in [0,1]; tgt (B,M,5). Dihedral + photometric jitter."""
    B = img.shape[0]
    dev = img.device
    r = torch.rand(B, 4, generator=gen).to(dev)
    choice = (r[:, 0] * 8).long().clamp(max=7)
    out, tgt = dihedral(img, tgt, choice)
    gain = (0.7 + 0.6 * r[:, 1]).view(B, 1, 1, 1)
    gamma = torch.exp(-0.35 + 0.7 * r[:, 2]).view(B, 1, 1, 1)
    sigma = (0.03 * r[:, 3]).view(B, 1, 1, 1)
    noise = torch.randn(out.shape, device=dev) * sigma
    out = (out.clamp(1e-4, 1).pow(gamma) * gain + noise).clamp(0, 1)
    return out, tgt


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #


def _to_device(ds: Dataset, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    imgs = torch.from_numpy(ds.images).unsqueeze(1).to(device)  # uint8
    tgts = torch.from_numpy(pad_targets(ds.boxes, ds.labels)).to(device)
    return imgs, tgts


def train(
    ds: Dataset,
    cfg: TrainConfig,
    init: OrbitNet | None = None,
    log=print,
    replay: Dataset | None = None,
) -> tuple[OrbitNet, dict]:
    """Train on `ds`. If `replay` is given, `cfg.replay_fraction` of every batch is
    drawn from it instead (e.g. synthetic data mixed into a small real set)."""
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = init if init is not None else build_model(cfg.width)
    model = model.to(device).train()
    imgs, tgts = _to_device(ds, device)
    n = len(ds)
    n_rep = round(cfg.replay_fraction * cfg.batch_size) if replay is not None else 0
    if n_rep:
        r_imgs, r_tgts = _to_device(replay, device)
        m = max(tgts.shape[1], r_tgts.shape[1])
        tgts = torch.nn.functional.pad(tgts, (0, 0, 0, m - tgts.shape[1]), value=-1)
        r_tgts = torch.nn.functional.pad(r_tgts, (0, 0, 0, m - r_tgts.shape[1]), value=-1)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_at(step: int) -> float:
        if step < cfg.warmup:
            return cfg.lr * (step + 1) / cfg.warmup
        p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * p))

    history = []
    t0 = time.time()
    running: dict[str, float] = {}
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        idx = torch.randint(0, n, (cfg.batch_size - n_rep,), generator=gen).to(device)
        x = imgs[idx].float() / 255.0
        t = tgts[idx]
        if n_rep:
            ridx = torch.randint(0, len(replay), (n_rep,), generator=gen).to(device)
            x = torch.cat([x, r_imgs[ridx].float() / 255.0])
            t = torch.cat([t, r_tgts[ridx]])
        if cfg.augment:
            x, t = augment(x, t, gen)
        out = model(x)
        loss, parts = compute_loss(out, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        for k, v in {"loss": float(loss.detach()), **parts}.items():
            running[k] = running.get(k, 0.0) + v
        if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.steps:
            cnt = cfg.log_every if (step + 1) % cfg.log_every == 0 else (step + 1) % cfg.log_every
            avg = {k: v / cnt for k, v in running.items()}
            running = {}
            history.append({"step": step + 1, "time_s": round(time.time() - t0, 1), **avg})
            log(
                f"step {step + 1:5d}/{cfg.steps}  "
                + "  ".join(f"{k}={v:.4f}" for k, v in avg.items())
                + f"  ({time.time() - t0:.0f}s)"
            )
    model.eval()
    return model, {"history": history, "train_time_s": time.time() - t0, "config": asdict(cfg)}


@torch.no_grad()
def predict(
    model: OrbitNet,
    images: np.ndarray,
    device: torch.device | str = "auto",
    batch_size: int = 256,
    score_thr: float = 0.01,
):
    device = pick_device(device) if isinstance(device, str) else device
    model = model.to(device).eval()
    preds = []
    for s in range(0, len(images), batch_size):
        x = torch.from_numpy(images[s : s + batch_size]).unsqueeze(1).to(device).float() / 255.0
        hm, wh, off = model(x)
        preds.extend(decode_torch(torch.sigmoid(hm), wh, off, score_thr=score_thr))
    return preds


def evaluate_model(model: OrbitNet, ds: Dataset, device: str | torch.device = "auto", full: bool = False) -> dict:
    preds = predict(model, ds.images, device)
    gts = list(zip(ds.boxes, ds.labels))
    res = evaluate(preds, gts, NUM_CLASSES, 0.5)
    out = {"map50": res["map"], "ap50": res["ap"], "n_gt": res["n_gt"]}
    if full:
        out["map50_95"] = evaluate_coco_range(preds, gts, NUM_CLASSES)
    return out


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


def save_checkpoint(model: OrbitNet, path: str | Path, info: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "width": model.width,
            "num_classes": model.num_classes,
        },
        path,
    )
    if info is not None:
        path.with_suffix(".json").write_text(json.dumps(info, indent=2))


def load_checkpoint(path: str | Path) -> OrbitNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ck["width"], ck["num_classes"])
    model.load_state_dict(ck["state_dict"])
    return model.eval()
