"""``orbitlite`` command-line interface.

orbitlite generate    render the synthetic source / target datasets
orbitlite train       train a detector (e.g. synthetic pretraining)
orbitlite experiment  data-efficiency sweep (scratch vs. synthetic init)
orbitlite export      checkpoint -> ONNX (FP32)
orbitlite quantize    ONNX FP32 -> FP16 + INT8 variants
orbitlite bench       accuracy + CPU latency of every ONNX model
orbitlite report      results/*.json -> results/report.md + charts
orbitlite trt         optional TensorRT build/benchmark (skips if absent)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROFILES = {
    # split: (domain, n_images, seed)
    "full": {
        "source_train": ("source", 20000, 1),
        "source_test": ("source", 1000, 2),
        "target_pool": ("target", 2000, 3),
        "target_test": ("target", 1000, 4),
    },
    "quick": {
        "source_train": ("source", 600, 1),
        "source_test": ("source", 100, 2),
        "target_pool": ("target", 200, 3),
        "target_test": ("target", 100, 4),
    },
}


def cmd_generate(a: argparse.Namespace) -> None:
    from . import data

    if a.domain:
        splits = {Path(a.out).stem: (a.domain, a.n, a.seed)}
        out_dir = Path(a.out).parent
    else:
        splits = PROFILES[a.profile]
        out_dir = Path(a.out_dir)
    for name, (domain, n, seed) in splits.items():
        t0 = time.time()
        ds = data.generate(domain, n, seed, workers=a.workers, image_size=a.image_size)
        data.save(ds, out_dir / f"{name}.npz")
        print(
            f"{name:14s} domain={domain:6s} images={n:6d} objects={ds.num_objects():6d} "
            f"({time.time() - t0:.1f}s) -> {out_dir / f'{name}.npz'}"
        )


def cmd_train(a: argparse.Namespace) -> None:
    from .data import load
    from .train import TrainConfig, evaluate_model, load_checkpoint, save_checkpoint, train

    ds = load(a.train)
    cfg = TrainConfig(
        steps=a.steps, batch_size=a.batch_size, lr=a.lr, width=a.width, seed=a.seed, device=a.device, warmup=a.warmup
    )
    init = load_checkpoint(a.init) if a.init else None
    print(f"training on {a.train}: {len(ds)} images, {ds.num_objects()} objects")
    model, info = train(ds, cfg, init=init)
    info["n_train_images"] = len(ds)
    info["train_path"] = a.train
    for path in a.eval or []:
        r = evaluate_model(model, load(path), a.device, full=True)
        info.setdefault("eval", {})[Path(path).stem] = r
        print(f"eval {Path(path).stem}: mAP50={r['map50']:.4f}  mAP50:95={r['map50_95']:.4f}")
    save_checkpoint(model, a.out, info)
    print(f"saved {a.out}")


def _parse_lr(items: list[str] | None, many: bool) -> dict:
    out: dict = {}
    for it in items or []:
        arm, vals = it.split("=", 1)
        v = [float(x) for x in vals.split(",")]
        out[arm] = v if many else v[0]
    return out


def cmd_experiment(a: argparse.Namespace) -> None:
    from .experiment import DEFAULT_LR, ExperimentConfig, lr_at_edge, run, select_lr

    lr = dict(DEFAULT_LR)
    if a.pilot and Path(a.pilot).exists() and not a.lr_grid:
        lr.update(select_lr(a.pilot))
        print(f"learning rates selected on the validation split ({a.pilot}): {lr}")
        for arm, v in lr_at_edge(a.pilot).items():
            print(f"warning: {arm} lr={v:g} is at the edge of the pilot grid; extend the grid", file=sys.stderr)
    lr.update(_parse_lr(a.lr, False))
    cfg = ExperimentConfig(
        pool=a.pool,
        test=a.test,
        synthetic=a.synthetic,
        pretrained=a.pretrained,
        out=a.out,
        arms=tuple(a.arms),
        fractions=tuple(a.fractions),
        seeds=tuple(a.seeds),
        steps=a.steps,
        lr=lr,
        holdout=a.holdout,
        jobs=a.jobs,
        device=a.device,
        save_dir=a.save_dir,
    )
    out = run(cfg, lr_grid=_parse_lr(a.lr_grid, True) or None, append=a.append)
    for row in out["summary"]:
        print(
            f"{row['arm']:18s} lr={row['lr']:<7g} frac={row['fraction']:<5g} n={row['n_images']:<5d} "
            f"mAP50={row['map50_mean']:.3f} ± {row['map50_std']:.3f}"
        )


def cmd_export(a: argparse.Namespace) -> None:
    from .export import export_onnx
    from .train import load_checkpoint

    model = load_checkpoint(a.ckpt)
    export_onnx(model, a.out, image_size=a.image_size)
    print(f"exported {a.out} (input 1x1x{a.image_size}x{a.image_size})")
    for size in a.scaling_sizes:
        out = Path(a.out).parent / "scaling" / f"fp32_{size}.onnx"
        export_onnx(model, out, image_size=size)
        print(f"exported {out} (input 1x1x{size}x{size}, latency study only)")


def cmd_quantize(a: argparse.Namespace) -> None:
    from .bench import tile_images
    from .data import load
    from .quantize import RECIPES_BY_NAME, QuantRecipe, convert_fp16, quantize_int8

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = load(a.calib)
    rng = __import__("numpy").random.default_rng(0)
    cal_imgs = calib.images[rng.permutation(len(calib))[: a.n_calib]]
    convert_fp16(a.onnx, out_dir / "fp16.onnx")
    print(f"wrote {out_dir / 'fp16.onnx'}")
    names = a.recipes or list(RECIPES_BY_NAME)
    for name in names:
        t0 = time.time()
        quantize_int8(a.onnx, out_dir / f"{name}.onnx", cal_imgs, RECIPES_BY_NAME[name])
        print(f"wrote {out_dir / f'{name}.onnx'} ({time.time() - t0:.1f}s)")
    for p in sorted((out_dir / "scaling").glob("fp32_*.onnx")):
        size = p.stem.split("_")[1]
        tiles = tile_images(cal_imgs[: 16 * 64], int(size) // cal_imgs.shape[1])
        convert_fp16(p, p.with_name(f"fp16_{size}.onnx"))
        quantize_int8(p, p.with_name(f"int8_{size}.onnx"), tiles, RECIPES_BY_NAME["int8_pc_minmax"])
        print(f"wrote scaling/fp16_{size}.onnx, scaling/int8_{size}.onnx")
    if a.study:
        # calibration-set study: which data, how much of it (best recipe fixed)
        sdir = out_dir / "calib_study"
        base = RECIPES_BY_NAME["int8_pc_minmax"]
        src = load(a.study_source)
        for dom, pool in (("target", calib.images), ("source", src.images)):
            perm = rng.permutation(len(pool))
            for n in (8, 32, 128, 512):
                r = QuantRecipe(**{**base.__dict__, "name": f"{dom}{n}"})
                quantize_int8(a.onnx, sdir / f"cal_{dom}_{n}.onnx", pool[perm[:n]], r)
                print(f"wrote {sdir / f'cal_{dom}_{n}.onnx'}")


def cmd_bench(a: argparse.Namespace) -> None:
    from .bench import (
        accuracy,
        compare_ranges,
        file_size_kb,
        latency_interleaved,
        machine_info,
        op_profile,
        paired_bootstrap,
        tile_images,
    )
    from .data import load
    from .quantize import RECIPES_BY_NAME

    test = load(a.test)
    models_dir = Path(a.models)
    order = ["fp32", "fp16", *RECIPES_BY_NAME, "int8_pc_minmax_ftctrl", "int8_pc_minmax_qat"]
    recipes = {k: v.__dict__ for k, v in RECIPES_BY_NAME.items()}
    for jp in (models_dir / "qat").glob("*.json"):
        recipes[jp.stem] = json.loads(jp.read_text())
    paths = sorted(models_dir.glob("*.onnx"), key=lambda p: order.index(p.stem) if p.stem in order else 99)
    out = {
        "machine": machine_info(),
        "test_set": a.test,
        "n_test_images": len(test),
        "latency_protocol": {"iters": a.iters, "rounds": a.rounds, "threads": a.threads},
        "models": [],
    }
    print(f"machine: {out['machine']}")
    from .quantize import weight_range_stats

    if (models_dir / "fp32.onnx").exists():
        out["weight_ranges"] = weight_range_stats(models_dir / "fp32.onnx")
    t0 = time.time()
    lat = latency_interleaved(paths, test.images, a.threads, a.iters, a.rounds)
    print(f"latency measured in {time.time() - t0:.0f}s")
    ref_preds = None
    for p in paths:
        acc, preds = accuracy(p, test, return_preds=True)
        if p.stem == "fp32":
            ref_preds = preds
        elif ref_preds is not None and a.bootstrap:
            acc.update(paired_bootstrap(ref_preds, preds, test, a.bootstrap))
        row = {
            "name": p.stem,
            "size_kb": file_size_kb(p),
            **acc,
            "recipe": recipes.get(p.stem),
            "latency": [lat[(str(p), t)] for t in a.threads],
        }
        out["models"].append(row)
        ls = "  ".join(f"{d['threads']}T p50={d['p50_ms']:.3f}ms p99={d['p99_ms']:.3f}ms" for d in row["latency"])
        print(f"{p.stem:24s} {row['size_kb']:8.1f} KB  mAP50={acc['map50']:.4f}  mAP50:95={acc['map50_95']:.4f}  {ls}")
    # resolution scaling (latency only): larger frames built by tiling test images
    scaling = sorted((models_dir / "scaling").glob("*.onnx"))
    if scaling:
        size = int(scaling[0].stem.rsplit("_", 1)[1])
        frames = tile_images(test.images[:1024], size // test.images.shape[1])
        lat = latency_interleaved(scaling, frames, a.threads, max(60, a.iters // 5), a.rounds, warmup=10)
        out["scaling"] = []
        for p in scaling:
            row = {
                "name": p.stem,
                "image_size": int(p.stem.rsplit("_", 1)[1]),
                "size_kb": file_size_kb(p),
                "latency": [lat[(str(p), t)] for t in a.threads],
            }
            out["scaling"].append(row)
            ls = "  ".join(f"{d['threads']}T p50={d['p50_ms']:.2f}ms" for d in row["latency"])
            print(f"scaling {p.stem:22s} {ls}")
    for p in sorted((models_dir / "qat").glob("fp32_*.onnx")):
        acc = accuracy(p, test)
        out.setdefault("qat_float", []).append({"name": p.stem, **acc})
        print(f"float reference {p.stem:16s} mAP50={acc['map50']:.4f}")
    # where does the time go? (fp32 vs int8, single thread, at the largest input)
    prof_dir = models_dir / "scaling" if (models_dir / "scaling").exists() else models_dir
    prof_models = sorted(prof_dir.glob("fp32*.onnx")) + sorted(prof_dir.glob("int8*.onnx"))
    if len(prof_models) >= 2:
        frames = (
            tile_images(test.images[:64], int(prof_models[0].stem.split("_")[-1]) // test.images.shape[1])
            if prof_dir.name == "scaling"
            else test.images
        )
        out["op_profile"] = {p.stem: op_profile(p, frames, threads=1) for p in prof_models[:1] + prof_models[-1:]}
        for k, v in out["op_profile"].items():
            print(f"profile {k}: " + ", ".join(f"{op} {ms:.2f}ms" for op, ms in v.items()))
    if (models_dir / "int8_pc_minmax.onnx").exists() and (models_dir / "int8_pc_entropy.onnx").exists():
        out["entropy_vs_minmax_ranges"] = compare_ranges(
            models_dir / "int8_pc_minmax.onnx", models_dir / "int8_pc_entropy.onnx"
        )
    study = sorted((models_dir / "calib_study").glob("*.onnx"))
    if study:
        out["calib_study"] = []
        for p in study:
            acc = accuracy(p, test)
            _, dom, n = p.stem.split("_")
            out["calib_study"].append({"domain": dom, "n_calib": int(n), **acc})
            print(f"calib {dom:6s} n={n:4s}  mAP50={acc['map50']:.4f}")
    out["machine"]["load_avg_after"] = machine_info()["load_avg_1_5_15"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


def cmd_qat(a: argparse.Namespace) -> None:
    import numpy as np

    from .data import load
    from .export import export_onnx
    from .model import fuse_for_inference
    from .qat import prepare_qat, strip_qat
    from .quantize import RECIPES_BY_NAME, QuantRecipe, quantize_int8
    from .train import TrainConfig, load_checkpoint, train

    ds, calib = load(a.train), load(a.calib)
    replay = load(a.replay) if a.replay else None
    cal_imgs = calib.images[np.random.default_rng(0).permutation(len(calib))[: a.n_calib]]
    base = RECIPES_BY_NAME["int8_pc_minmax"]
    out_dir = Path(a.out_dir)
    variants = [("qat", True)] + ([("ftctrl", False)] if a.control else [])
    for tag, fake_quant in variants:
        model = load_checkpoint(a.ckpt)
        model = prepare_qat(model) if fake_quant else fuse_for_inference(model)
        cfg = TrainConfig(steps=a.steps, lr=a.lr, warmup=50, seed=0, device=a.device, log_every=max(1, a.steps // 5))
        print(f"[{tag}] fine-tuning {a.steps} steps ({'with' if fake_quant else 'without'} fake quantisation)")
        model, _ = train(ds, cfg, init=model, replay=replay)
        model = strip_qat(model) if fake_quant else model.cpu().eval()
        fp = export_onnx(model, out_dir / "qat" / f"fp32_{tag}.onnx")
        r = QuantRecipe(
            **{
                **base.__dict__,
                "name": f"int8_pc_minmax_{tag}",
                "description": (
                    "per-channel, min/max, after QAT fine-tuning"
                    if fake_quant
                    else "per-channel, min/max, after the same fine-tuning without fake quant (control)"
                ),
            }
        )
        quantize_int8(fp, out_dir / f"{r.name}.onnx", cal_imgs, r)
        (out_dir / "qat" / f"{r.name}.json").write_text(json.dumps(r.__dict__))
        print(f"wrote {out_dir / f'{r.name}.onnx'}")


def cmd_report(a: argparse.Namespace) -> None:
    from .report import build_report

    path = build_report(Path(a.results), Path(a.data_dir), Path(a.runs))
    print(f"wrote {path}")


def cmd_trt(a: argparse.Namespace) -> None:
    from .trt import main as trt_main

    sys.exit(trt_main(a.onnx, a.out, a.int8))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="orbitlite", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="render synthetic datasets")
    g.add_argument("--profile", choices=list(PROFILES), default="full")
    g.add_argument("--out-dir", default="data")
    g.add_argument("--domain", choices=["source", "target"], help="render a single split instead")
    g.add_argument("--n", type=int, default=100)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="data/custom.npz")
    g.add_argument("--image-size", type=int, default=None)
    g.add_argument("--workers", type=int, default=None)
    g.set_defaults(func=cmd_generate)

    t = sub.add_parser("train", help="train a detector")
    t.add_argument("--train", default="data/source_train.npz")
    t.add_argument("--eval", nargs="*", default=["data/source_test.npz", "data/target_test.npz"])
    t.add_argument("--out", default="runs/pretrain.pt")
    t.add_argument("--init", default=None, help="checkpoint to fine-tune from")
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--warmup", type=int, default=200)
    t.add_argument("--width", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("experiment", help="data-efficiency sweep")
    e.add_argument("--pool", default="data/target_pool.npz")
    e.add_argument("--test", default="data/target_test.npz")
    e.add_argument("--synthetic", default="data/source_train.npz", help="replay data for synthetic_mixed")
    e.add_argument("--pretrained", default="runs/pretrain.pt")
    e.add_argument("--out", default="results/data_efficiency.json")
    e.add_argument("--save-dir", default="runs/finetune")
    e.add_argument("--arms", nargs="+", default=["scratch", "synthetic_finetune", "synthetic_mixed"])
    e.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0])
    e.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    e.add_argument("--steps", type=int, default=3000)
    e.add_argument("--lr", nargs="*", help="per-arm learning rate, e.g. scratch=2e-3")
    e.add_argument(
        "--pilot",
        default="results/pilot.json",
        help="pick each arm's lr from this pilot run if it exists (overridden by --lr)",
    )
    e.add_argument("--lr-grid", nargs="*", help="pilot mode: arm=lr1,lr2 ... runs every value")
    e.add_argument("--append", action="store_true", help="keep the runs already in --out and add these to them")
    e.add_argument(
        "--holdout", type=int, default=0, help="evaluate on the last N pool images (validation) instead of the test set"
    )
    e.add_argument("--jobs", type=int, default=3)
    e.add_argument("--device", default="auto")
    e.set_defaults(func=cmd_experiment)

    x = sub.add_parser("export", help="checkpoint -> ONNX")
    x.add_argument("--ckpt", default="runs/finetune/synthetic_finetune_f1_s0.pt")
    x.add_argument("--out", default="runs/onnx/fp32.onnx")
    x.add_argument("--image-size", type=int, default=128)
    x.add_argument(
        "--scaling-sizes",
        type=int,
        nargs="*",
        default=[512],
        help="extra input sizes exported for the latency-vs-resolution study",
    )
    x.set_defaults(func=cmd_export)

    q = sub.add_parser("quantize", help="FP16 + INT8 PTQ variants")
    q.add_argument("--onnx", default="runs/onnx/fp32.onnx")
    q.add_argument("--calib", default="data/target_pool.npz", help="images only; labels unused")
    q.add_argument("--n-calib", type=int, default=256)
    q.add_argument("--out-dir", default="runs/onnx")
    q.add_argument("--recipes", nargs="*", default=None)
    q.add_argument("--study", action="store_true", help="also run the calibration-data study")
    q.add_argument("--study-source", default="data/source_test.npz")
    q.set_defaults(func=cmd_quantize)

    b = sub.add_parser("bench", help="accuracy + latency of ONNX models")
    b.add_argument("--models", default="runs/onnx")
    b.add_argument("--test", default="data/target_test.npz")
    b.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    b.add_argument("--iters", type=int, default=1500, help="timed runs per model/thread setting")
    b.add_argument("--rounds", type=int, default=3, help="interleaved measurement rounds")
    b.add_argument("--bootstrap", type=int, default=300, help="paired-bootstrap resamples for Δ mAP CIs (0: off)")
    b.add_argument("--out", default="results/bench.json")
    b.set_defaults(func=cmd_bench)

    qa = sub.add_parser("qat", help="quantisation-aware fine-tuning, then INT8 export")
    qa.add_argument("--ckpt", default="runs/finetune/synthetic_finetune_f1_s0.pt")
    qa.add_argument("--train", default="data/target_pool.npz")
    qa.add_argument("--replay", default="data/source_train.npz", help="mix in synthetic data ('' to disable)")
    qa.add_argument("--calib", default="data/target_pool.npz")
    qa.add_argument("--n-calib", type=int, default=256)
    qa.add_argument("--steps", type=int, default=1000)
    qa.add_argument("--lr", type=float, default=1e-4)
    qa.add_argument("--control", action="store_true", help="also run the no-fake-quant control")
    qa.add_argument("--out-dir", default="runs/onnx")
    qa.add_argument("--device", default="auto")
    qa.set_defaults(func=cmd_qat)

    r = sub.add_parser("report", help="write results/report.md and charts")
    r.add_argument("--results", default="results")
    r.add_argument("--data-dir", default="data")
    r.add_argument("--runs", default="runs")
    r.set_defaults(func=cmd_report)

    tr = sub.add_parser("trt", help="TensorRT engine build + benchmark (needs tensorrt)")
    tr.add_argument("--onnx", default="runs/onnx/int8_pc_minmax.onnx")
    tr.add_argument("--out", default="results/trt.json")
    tr.add_argument("--int8", action="store_true", help="enable INT8 (for QDQ models)")
    tr.set_defaults(func=cmd_trt)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
