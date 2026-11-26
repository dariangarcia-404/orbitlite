"""Data-efficiency experiment: mAP on the target domain vs. fraction of labelled
target data, training from scratch vs. initialising from the synthetic
(source-domain) pretrained model.

Protocol (identical for both arms): for seed s, a fixed permutation of the
target pool is drawn and the first k% images are used, so subsets are nested
across fractions. Each run trains for the same number of steps with the same
optimiser, schedule and augmentation; the only difference is the initial
weights. Every run is evaluated on the same held-out target test set.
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


@dataclass
class ExperimentConfig:
    pool: str = "data/target_pool.npz"
    test: str = "data/target_test.npz"
    pretrained: str = "runs/pretrain.pt"
    out: str = "results/data_efficiency.json"
    fractions: tuple[float, ...] = DEFAULT_FRACTIONS
    seeds: tuple[int, ...] = (0, 1, 2)
    steps: int = 1500
    batch_size: int = 64
    lr: float = 1e-3
    warmup: int = 100
    jobs: int = 2
    device: str = "auto"
    save_dir: str = "runs/finetune"
    extra: dict = field(default_factory=dict)


def _run_one(args: tuple[dict, str, float, int]) -> dict:
    # imported here so worker processes initialise torch themselves
    from .data import load
    from .train import TrainConfig, evaluate_model, load_checkpoint, save_checkpoint, train

    cfg_d, arm, frac, seed = args
    cfg = ExperimentConfig(**cfg_d)
    pool, test = load(cfg.pool), load(cfg.test)
    perm = np.random.default_rng(1000 + seed).permutation(len(pool))
    k = max(1, round(frac * len(pool)))
    sub = pool.subset(np.sort(perm[:k]))
    init = load_checkpoint(cfg.pretrained) if arm == "synthetic_pretrain" else None
    tc = TrainConfig(steps=cfg.steps, batch_size=cfg.batch_size, lr=cfg.lr, warmup=cfg.warmup,
                     seed=seed, device=cfg.device, log_every=10**9)
    t0 = time.time()
    model, info = train(sub, tc, init=init, log=lambda *_: None)
    ev = evaluate_model(model, test, cfg.device)
    name = f"{arm}_f{frac:g}_s{seed}"
    save_checkpoint(model, Path(cfg.save_dir) / f"{name}.pt")
    return {"arm": arm, "fraction": frac, "n_images": k, "n_objects": sub.num_objects(), "seed": seed,
            "map50": ev["map50"], "ap50": ev["ap50"], "train_time_s": time.time() - t0,
            "final_loss": info["history"][-1]["loss"]}


def run(cfg: ExperimentConfig, log=print) -> dict:
    from .data import load
    from .train import evaluate_model, load_checkpoint

    jobs = [(asdict(cfg), arm, f, s) for s in cfg.seeds for f in cfg.fractions
            for arm in ("scratch", "synthetic_pretrain")]
    log(f"data-efficiency: {len(jobs)} runs, {cfg.jobs} in parallel, {cfg.steps} steps each")
    results = []
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(cfg.jobs, mp_context=ctx) as ex:
        for r in ex.map(_run_one, jobs):
            results.append(r)
            log(f"  [{len(results):3d}/{len(jobs)}] {r['arm']:18s} frac={r['fraction']:<5g} "
                f"n={r['n_images']:<5d} seed={r['seed']}  mAP50={r['map50']:.3f}  "
                f"({r['train_time_s']:.0f}s, total {time.time() - t0:.0f}s)")
    # zero-label reference point: the synthetic model applied directly
    zero = evaluate_model(load_checkpoint(cfg.pretrained), load(cfg.test), cfg.device)
    out = {"config": asdict(cfg), "runs": results, "synthetic_only": zero,
           "summary": summarize(results), "total_time_s": time.time() - t0}
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.out).write_text(json.dumps(out, indent=2))
    return out


def summarize(results: list[dict]) -> list[dict]:
    rows = []
    for arm in ("scratch", "synthetic_pretrain"):
        for f in sorted({r["fraction"] for r in results}):
            v = [r["map50"] for r in results if r["arm"] == arm and r["fraction"] == f]
            n = [r["n_images"] for r in results if r["arm"] == arm and r["fraction"] == f]
            if v:
                rows.append({"arm": arm, "fraction": f, "n_images": int(n[0]),
                             "map50_mean": float(np.mean(v)), "map50_std": float(np.std(v)),
                             "n_seeds": len(v)})
    return rows
