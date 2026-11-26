"""Data-efficiency experiment: mAP on the target domain vs. number of labelled
target images, for three ways of training:

* ``scratch``            -- random init, target labels only
* ``synthetic_finetune`` -- init from the synthetic (source-domain) model, then
                            fine-tune on target labels only
* ``synthetic_mixed``    -- same init, but every fine-tuning batch is half
                            target images, half synthetic images ("replay")

Protocol: for seed s a fixed permutation of the target pool is drawn and the
first k images are used, so subsets are nested across fractions. Every run uses
the same number of optimiser steps, batch size, schedule and augmentation. The
learning rate of each arm was picked on a validation split carved out of the
target pool (``--holdout``, ``make pilot``); the test set is
only used for the final numbers.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_FRACTIONS = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
ARMS = ("scratch", "synthetic_finetune", "synthetic_mixed")
DEFAULT_LR = {"scratch": 2e-3, "synthetic_finetune": 5e-4, "synthetic_mixed": 5e-4}


@dataclass
class ExperimentConfig:
    pool: str = "data/target_pool.npz"
    test: str = "data/target_test.npz"
    synthetic: str = "data/source_train.npz"
    pretrained: str = "runs/pretrain.pt"
    out: str = "results/data_efficiency.json"
    arms: tuple[str, ...] = ARMS
    fractions: tuple[float, ...] = DEFAULT_FRACTIONS
    seeds: tuple[int, ...] = (0, 1, 2)
    steps: int = 3000
    batch_size: int = 64
    lr: dict = field(default_factory=lambda: dict(DEFAULT_LR))
    warmup: int = 100
    replay_fraction: float = 0.5
    holdout: int = 0  # >0: evaluate on the last `holdout` pool images instead of the test set
    jobs: int = 3
    device: str = "auto"
    save_dir: str = "runs/finetune"


def _split(cfg: ExperimentConfig, pool, seed: int, frac: float):
    if cfg.holdout:
        perm = np.random.default_rng(12345).permutation(len(pool))
        val = pool.subset(np.sort(perm[-cfg.holdout :]))
        pool = pool.subset(np.sort(perm[: -cfg.holdout]))
    else:
        val = None
    perm = np.random.default_rng(1000 + seed).permutation(len(pool))
    k = max(1, round(frac * len(pool)))
    return pool.subset(np.sort(perm[:k])), val


def _run_one(args: tuple[dict, str, float, int, float]) -> dict:
    # imported here so that spawned worker processes initialise torch themselves
    from .data import load
    from .train import TrainConfig, evaluate_model, load_checkpoint, save_checkpoint, train

    cfg_d, arm, frac, seed, lr = args
    cfg = ExperimentConfig(**cfg_d)
    sub, val = _split(cfg, load(cfg.pool), seed, frac)
    test = val if val is not None else load(cfg.test)
    init = load_checkpoint(cfg.pretrained) if arm != "scratch" else None
    replay = load(cfg.synthetic) if arm == "synthetic_mixed" else None
    tc = TrainConfig(
        steps=cfg.steps,
        batch_size=cfg.batch_size,
        lr=lr,
        warmup=cfg.warmup,
        seed=seed,
        device=cfg.device,
        log_every=10**9,
        replay_fraction=cfg.replay_fraction,
    )
    t0 = time.time()
    model, info = train(sub, tc, init=init, log=lambda *_: None, replay=replay)
    ev = evaluate_model(model, test, cfg.device)
    if not cfg.holdout:
        save_checkpoint(model, Path(cfg.save_dir) / f"{arm}_f{frac:g}_s{seed}.pt")
    return {
        "arm": arm,
        "fraction": frac,
        "n_images": len(sub),
        "n_objects": sub.num_objects(),
        "seed": seed,
        "lr": lr,
        "map50": ev["map50"],
        "ap50": ev["ap50"],
        "train_time_s": time.time() - t0,
        "final_loss": info["history"][-1]["loss"],
    }


def run(cfg: ExperimentConfig, log=print, lr_grid: dict | None = None, append: bool = False) -> dict:
    """Run the sweep. With `lr_grid` ({arm: [lr, ...]}) every listed lr is run
    (pilot mode); otherwise each arm uses cfg.lr[arm]. With `append`, runs
    already in `cfg.out` are kept (a re-run of the same arm/lr/fraction/seed
    replaces the old one), so a pilot grid can be extended without re-running it."""
    from .data import load
    from .train import evaluate_model, load_checkpoint

    grid = lr_grid or {a: [cfg.lr[a]] for a in cfg.arms}
    jobs = [
        (asdict(cfg), arm, f, s, lr) for s in cfg.seeds for f in cfg.fractions for arm in cfg.arms for lr in grid[arm]
    ]
    log(f"data-efficiency: {len(jobs)} runs, {cfg.jobs} in parallel, {cfg.steps} steps each")
    results = []
    t0 = time.time()
    with ProcessPoolExecutor(cfg.jobs, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_run_one, jobs):
            results.append(r)
            log(
                f"  [{len(results):3d}/{len(jobs)}] {r['arm']:18s} lr={r['lr']:<7g} frac={r['fraction']:<5g} "
                f"n={r['n_images']:<5d} seed={r['seed']}  mAP50={r['map50']:.3f}  "
                f"({r['train_time_s']:.0f}s, total {time.time() - t0:.0f}s)"
            )
    total = time.time() - t0
    if append and Path(cfg.out).exists():
        results = merge_runs(json.loads(Path(cfg.out).read_text())["runs"], results)
    out = {"config": asdict(cfg), "runs": results, "summary": summarize(results), "total_time_s": total}
    if not cfg.holdout:
        # zero-label reference point: the synthetic model applied directly
        out["synthetic_only"] = evaluate_model(load_checkpoint(cfg.pretrained), load(cfg.test), cfg.device)
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.out).write_text(json.dumps(out, indent=2))
    return out


def merge_runs(old: list[dict], new: list[dict]) -> list[dict]:
    """Union of two run lists; a run in `new` replaces one in `old` with the same
    arm, lr, fraction and seed."""
    key = lambda r: (r["arm"], r["lr"], r["fraction"], r["seed"])  # noqa: E731
    fresh = {key(r) for r in new}
    return [r for r in old if key(r) not in fresh] + list(new)


def lr_at_edge(pilot_path: str | Path) -> dict[str, float]:
    """Arms whose selected learning rate is the smallest or largest value tried,
    i.e. the optimum may lie outside the searched grid. {arm: selected lr}."""
    rows = json.loads(Path(pilot_path).read_text())["summary"]
    best = select_lr(pilot_path)
    out = {}
    for arm, lr in best.items():
        grid = sorted({r["lr"] for r in rows if r["arm"] == arm})
        if len(grid) < 3 or lr in (grid[0], grid[-1]):
            out[arm] = lr
    return out


def select_lr(pilot_path: str | Path) -> dict[str, float]:
    """Best learning rate per arm from a pilot run: highest mean validation mAP@0.5
    averaged over the labelled-set sizes in the pilot."""
    rows = json.loads(Path(pilot_path).read_text())["summary"]
    score: dict[tuple[str, float], list[float]] = {}
    for r in rows:
        score.setdefault((r["arm"], r["lr"]), []).append(r["map50_mean"])
    best: dict[str, tuple[float, float]] = {}
    for (arm, lr), v in score.items():
        m = float(np.mean(v))
        if arm not in best or m > best[arm][1]:
            best[arm] = (lr, m)
    return {arm: lr for arm, (lr, _) in best.items()}


def summarize(results: list[dict]) -> list[dict]:
    rows = []
    keys = sorted(
        {(r["arm"], r["lr"], r["fraction"]) for r in results},
        key=lambda k: (ARMS.index(k[0]) if k[0] in ARMS else 9, k[1], k[2]),
    )
    for arm, lr, f in keys:
        sel = [r for r in results if (r["arm"], r["lr"], r["fraction"]) == (arm, lr, f)]
        v = [r["map50"] for r in sel]
        rows.append(
            {
                "arm": arm,
                "lr": lr,
                "fraction": f,
                "n_images": int(sel[0]["n_images"]),
                "map50_mean": float(np.mean(v)),
                "map50_std": float(np.std(v)),
                "n_seeds": len(v),
            }
        )
    return rows
