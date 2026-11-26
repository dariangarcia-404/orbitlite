"""Accuracy and latency of ONNX models under onnxruntime (CPU EP)."""

from __future__ import annotations

import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import NUM_CLASSES
from .centernet import decode_numpy
from .data import Dataset
from .export import INPUT_NAME
from .metrics import evaluate, evaluate_coco_range


def make_session(path: str | Path, threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def predict_onnx(sess: ort.InferenceSession, images: np.ndarray, score_thr: float = 0.01):
    preds = []
    for img in images:
        x = img[None, None].astype(np.float32) / 255.0
        heat, wh, off = sess.run(None, {INPUT_NAME: x})
        preds.append(decode_numpy(heat[0], wh[0], off[0], score_thr=score_thr))
    return preds


def accuracy(path: str | Path, ds: Dataset, threads: int = 4, return_preds: bool = False):
    sess = make_session(path, threads)
    preds = predict_onnx(sess, ds.images)
    gts = list(zip(ds.boxes, ds.labels))
    r = evaluate(preds, gts, NUM_CLASSES, 0.5)
    out = {"map50": r["map"], "ap50": r["ap"], "map50_95": evaluate_coco_range(preds, gts, NUM_CLASSES)}
    return (out, preds) if return_preds else out


def paired_bootstrap(preds_a, preds_b, ds: Dataset, n: int = 300, seed: int = 0) -> dict:
    """95% CI of mAP@0.5(b) - mAP@0.5(a) by resampling test images with replacement
    (the same resample for both models, so shared difficulty cancels out)."""
    rng = np.random.default_rng(seed)
    gts = list(zip(ds.boxes, ds.labels))
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(gts), len(gts))
        g = [gts[j] for j in idx]
        diffs[i] = (
            evaluate([preds_b[j] for j in idx], g, NUM_CLASSES)["map"]
            - evaluate([preds_a[j] for j in idx], g, NUM_CLASSES)["map"]
        )
    return {"delta_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "n_boot": n}


def latency_samples(
    path: str | Path,
    images: np.ndarray,
    threads: int = 1,
    warmup: int = 50,
    iters: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-1 wall-clock times in ms: (session.run only, run + numpy decode).
    Cycles through real images rather than re-feeding one tensor."""
    sess = make_session(path, threads)
    xs = [img[None, None].astype(np.float32) / 255.0 for img in images[: min(len(images), 64)]]
    for i in range(warmup):
        sess.run(None, {INPUT_NAME: xs[i % len(xs)]})
    model_t, total_t = np.empty(iters), np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter_ns()
        heat, wh, off = sess.run(None, {INPUT_NAME: xs[i % len(xs)]})
        t1 = time.perf_counter_ns()
        decode_numpy(heat[0], wh[0], off[0])
        t2 = time.perf_counter_ns()
        model_t[i] = (t1 - t0) / 1e6
        total_t[i] = (t2 - t0) / 1e6
    return model_t, total_t


def summarize_latency(model_t: np.ndarray, total_t: np.ndarray, threads: int) -> dict:
    return {
        "threads": threads,
        "iters": len(model_t),
        "p50_ms": float(np.percentile(model_t, 50)),
        "p90_ms": float(np.percentile(model_t, 90)),
        "p99_ms": float(np.percentile(model_t, 99)),
        "mean_ms": float(model_t.mean()),
        "e2e_p50_ms": float(np.percentile(total_t, 50)),
        "e2e_p99_ms": float(np.percentile(total_t, 99)),
    }


def latency(path: str | Path, images: np.ndarray, threads: int = 1, warmup: int = 50, iters: int = 500) -> dict:
    return summarize_latency(*latency_samples(path, images, threads, warmup, iters), threads)


def latency_interleaved(
    paths: list[Path], images: np.ndarray, threads: list[int], iters: int, rounds: int = 3, warmup: int = 50
) -> dict[tuple[str, int], dict]:
    """Measure every (model, threads) pair in `rounds` interleaved rounds and pool
    the samples, so slow drift in background load does not favour any one model."""
    pooled: dict[tuple[str, int], list] = {}
    for _ in range(rounds):
        for p in paths:
            for t in threads:
                m, e = latency_samples(p, images, t, warmup, max(1, iters // rounds))
                a = pooled.setdefault((str(p), t), [[], []])
                a[0].append(m)
                a[1].append(e)
    return {k: summarize_latency(np.concatenate(v[0]), np.concatenate(v[1]), k[1]) for k, v in pooled.items()}


def tile_images(images: np.ndarray, factor: int) -> np.ndarray:
    """Stack factor x factor consecutive images into larger frames (N // f^2, f*H, f*W)."""
    if factor <= 1:
        return images
    n = (len(images) // factor**2) * factor**2
    if n == 0:
        raise ValueError("not enough images to tile")
    h, w = images.shape[1:]
    x = images[:n].reshape(-1, factor, factor, h, w).transpose(0, 1, 3, 2, 4)
    return x.reshape(-1, factor * h, factor * w)


def file_size_kb(path: str | Path) -> float:
    return os.path.getsize(path) / 1024.0


def machine_info() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "cpu_count": os.cpu_count(),
        "load_avg_1_5_15": [round(x, 2) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None,
    }
    if platform.system() == "Darwin":
        try:
            info["cpu"] = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # pragma: no cover
            pass
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
        except Exception:  # pragma: no cover
            pass
    return info


def op_profile(path: str | Path, images: np.ndarray, threads: int = 1, runs: int = 50) -> dict[str, float]:
    """Mean kernel time per run (ms) by operator type, using onnxruntime's
    profiler. Convolutions are split into depthwise (group > 1) and dense."""
    import json as _json
    import tempfile

    import onnx

    with tempfile.TemporaryDirectory() as tmp:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        so.enable_profiling = True
        so.profile_file_prefix = str(Path(tmp) / "prof")
        so.optimized_model_filepath = str(Path(tmp) / "opt.onnx")
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        groups = {
            n.name: next((a.i for a in n.attribute if a.name == "group"), 1)
            for n in onnx.load(so.optimized_model_filepath).graph.node
        }
        x = images[0][None, None].astype(np.float32) / 255.0
        for _ in range(runs):
            sess.run(None, {INPUT_NAME: x})
        events = _json.loads(Path(sess.end_profiling()).read_text())
    agg: dict[str, float] = {}
    for e in events:
        if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
            op = e["args"]["op_name"]
            if "Conv" in op:
                op = "Conv (depthwise)" if groups.get(e["name"][: -len("_kernel_time")], 1) > 1 else "Conv (dense)"
            agg[op] = agg.get(op, 0.0) + e["dur"] / 1000.0 / runs
    return dict(sorted(agg.items(), key=lambda kv: -kv[1]))


def activation_ranges(path: str | Path) -> dict[str, tuple[float, float]]:
    """Per-tensor activation ranges [lo, hi] implied by a QDQ model's scales/zero points."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(path))
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    out = {}
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[1] in init and init[n.input[1]].size == 1:
            scale = float(init[n.input[1]].item())
            zp = init[n.input[2]] if len(n.input) > 2 and n.input[2] in init else np.array(0, np.uint8)
            info = np.iinfo(zp.dtype)
            out[n.input[0]] = (scale * (info.min - int(zp.item())), scale * (info.max - int(zp.item())))
    return out


def compare_ranges(ref: str | Path, other: str | Path) -> dict:
    """How much narrower are `other`'s activation ranges than `ref`'s?"""
    a, b = activation_ranges(ref), activation_ranges(other)
    ratios = {k: b[k][1] / a[k][1] for k in a if k in b and a[k][1] > 0}
    out_keys = [k for k in ratios if k.startswith(("heatmap", "wh", "offset"))]
    inner = [v for k, v in ratios.items() if k not in out_keys and k != INPUT_NAME]
    return {
        "median_hi_ratio": float(np.median(inner)),
        "min_hi_ratio": float(np.min(inner)),
        "outputs": {k.split("_")[0]: {"ref_hi": a[k][1], "other_hi": b[k][1]} for k in out_keys},
    }
