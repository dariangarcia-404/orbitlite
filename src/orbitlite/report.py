"""Turn the JSON results into results/report.md plus PNG charts.

Every number in the report is read from files written by the other commands;
nothing is typed in by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from . import CLASSES

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BOX_COLORS = [(57, 135, 229), (235, 104, 52), (27, 175, 122)]  # per class
ARM_LABEL = {"scratch": "From scratch (target labels only)",
             "synthetic_pretrain": "Synthetic pretraining + fine-tune"}


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #


def chart_data_efficiency(de: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    _style(ax)
    for arm, color, marker in (("scratch", ORANGE, "s"), ("synthetic_pretrain", BLUE, "o")):
        rows = [r for r in de["summary"] if r["arm"] == arm]
        x = np.array([r["n_images"] for r in rows])
        m = np.array([r["map50_mean"] for r in rows])
        s = np.array([r["map50_std"] for r in rows])
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, m, color=color, linewidth=2, marker=marker, markersize=6, label=ARM_LABEL[arm])
        ax.annotate(f"{m[-1]:.2f}", (x[-1], m[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    zero = de["synthetic_only"]["map50"]
    ax.axhline(zero, color=GREY, linestyle="--", linewidth=1.2)
    ax.annotate(f"synthetic only, 0 target labels: {zero:.2f}", (ax.get_xlim()[0], zero),
                xytext=(4, 4), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    xt = [r["n_images"] for r in de["summary"] if r["arm"] == "scratch"]
    ax.set_xticks(xt)
    ax.set_xticklabels([str(v) for v in xt])
    ax.minorticks_off()
    ax.set_xlabel("Labelled target-domain training images (log scale)", color=INK2)
    ax.set_ylabel("mAP@0.5 on held-out target test set", color=INK2)
    ax.set_ylim(0, 1)
    n_seeds = de["summary"][0]["n_seeds"]
    ax.set_title(f"Data efficiency (mean ± std over {n_seeds} seeds)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_quantization(bench: dict, out: Path) -> None:
    models = bench["models"]
    names = [m["name"] for m in models]
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.45 * len(names) + 1.6), dpi=150, sharey=True)
    panels = [
        ("mAP@0.5 (target test)", [m["map50"] for m in models], "{:.3f}"),
        ("Latency p50, 1 thread (ms)", [m["latency"][0]["p50_ms"] for m in models], "{:.2f}"),
        ("Model file size (KB)", [m["size_kb"] for m in models], "{:.0f}"),
    ]
    for ax, (title, vals, fmt) in zip(axes, panels):
        _style(ax)
        ax.grid(axis="y", visible=False)
        colors = [GREY if n == "fp32" else (AQUA if n == "fp16" else BLUE) for n in names]
        ax.barh(y, vals, color=colors, height=0.62)
        for yi, v in zip(y, vals):
            ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8.5, color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlim(0, max(vals) * 1.28)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _draw(img: np.ndarray, boxes, labels, scores=None, scale: int = 3, thr: float = 0.3) -> np.ndarray:
    im = Image.fromarray(img).convert("RGB").resize((img.shape[1] * scale, img.shape[0] * scale),
                                                    Image.NEAREST)
    d = ImageDraw.Draw(im)
    for i, (b, lab) in enumerate(zip(boxes, labels)):
        if scores is not None and scores[i] < thr:
            continue
        d.rectangle([b[0] * scale, b[1] * scale, b[2] * scale - 1, b[3] * scale - 1],
                    outline=BOX_COLORS[int(lab)], width=2)
    return np.asarray(im)


def _grid(tiles: list[np.ndarray], cols: int, pad: int = 4) -> np.ndarray:
    h, w, _ = tiles[0].shape
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * (h + pad) - pad, cols * (w + pad) - pad, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * (h + pad) : r * (h + pad) + h, c * (w + pad) : c * (w + pad) + w] = t
    return out


def chart_samples(data_dir: Path, out: Path, n: int = 8) -> None:
    from .data import load

    rows = []
    for split in ("source_test", "target_test"):
        p = data_dir / f"{split}.npz"
        if not p.exists():
            return
        ds = load(p)
        idx = [i for i in range(len(ds)) if len(ds.boxes[i])][:n]
        rows.extend(_draw(ds.images[i], ds.boxes[i], ds.labels[i], scale=2) for i in idx)
    Image.fromarray(_grid(rows, n)).save(out)


def chart_predictions(data_dir: Path, onnx_dir: Path, out: Path, n: int = 6) -> list[str] | None:
    from .bench import make_session, predict_onnx
    from .data import load

    test_p = data_dir / "target_test.npz"
    models = [onnx_dir / f"{m}.onnx" for m in ("fp32", "int8_pc_minmax")]
    if not test_p.exists() or not all(m.exists() for m in models):
        return None
    ds = load(test_p)
    idx = [i for i in range(len(ds)) if len(ds.boxes[i]) >= 2][:n]
    tiles = [_draw(ds.images[i], ds.boxes[i], ds.labels[i]) for i in idx]
    for m in models:
        preds = predict_onnx(make_session(m, 4), ds.images[idx])
        tiles += [_draw(ds.images[i], p[0], p[2], p[1]) for i, p in zip(idx, preds)]
    Image.fromarray(_grid(tiles, n)).save(out)
    return ["ground truth", "FP32 (score > 0.3)", "INT8 per-channel (score > 0.3)"]


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def _fmt_ap(aps: list[float]) -> str:
    return " / ".join("n/a" if a is None or np.isnan(a) else f"{a:.3f}" for a in aps)


def build_report(results: Path, data_dir: Path, runs: Path) -> Path:
    results.mkdir(parents=True, exist_ok=True)
    lines = ["# orbitlite results", "",
             "Generated by `orbitlite report` from the JSON files in this directory. "
             "Do not edit by hand; re-run `make all`.", ""]

    # pretraining / domain gap -------------------------------------------------
    pre = _load(runs / "pretrain.json")
    if pre:
        summary = {"train_time_s": pre["train_time_s"], "config": pre["config"], "eval": pre.get("eval", {}),
                   "final_loss": pre["history"][-1]}
        (results / "pretrain.json").write_text(json.dumps(summary, indent=2))
    pre = _load(results / "pretrain.json")
    if pre:
        lines += ["## 1. Synthetic pretraining and the domain gap", "",
                  f"Trained on the source (synthetic) domain only: {pre['config']['steps']} steps, batch "
                  f"{pre['config']['batch_size']}, {pre['train_time_s'] / 60:.1f} min.", "",
                  f"| Evaluated on | mAP@0.5 | mAP@0.5:0.95 | AP@0.5 per class ({' / '.join(CLASSES)}) |",
                  "|---|---|---|---|"]
        for k, v in pre["eval"].items():
            lines.append(f"| {k} | {v['map50']:.3f} | {v['map50_95']:.3f} | {_fmt_ap(v['ap50'])} |")
        lines.append("")

    # data efficiency ----------------------------------------------------------
    de = _load(results / "data_efficiency.json")
    if de:
        chart_data_efficiency(de, results / "data_efficiency.png")
        cfg = de["config"]
        lines += ["## 2. Data efficiency", "",
                  f"Each run: {cfg['steps']} steps, batch {cfg['batch_size']}, lr {cfg['lr']}, same "
                  f"augmentation; only the initial weights differ. Seeds: {list(cfg['seeds'])}. "
                  f"Zero-label point (synthetic model, no fine-tuning): "
                  f"mAP@0.5 = {de['synthetic_only']['map50']:.3f}.", "",
                  "![data efficiency](data_efficiency.png)", "",
                  "| Labelled target images | From scratch | Synthetic pretrain + fine-tune | Δ |",
                  "|---|---|---|---|"]
        sc = {r["fraction"]: r for r in de["summary"] if r["arm"] == "scratch"}
        sp = {r["fraction"]: r for r in de["summary"] if r["arm"] == "synthetic_pretrain"}
        for f in sorted(sc):
            a, b = sc[f], sp[f]
            lines.append(f"| {a['n_images']} ({f:.0%}) | {a['map50_mean']:.3f} ± {a['map50_std']:.3f} | "
                         f"{b['map50_mean']:.3f} ± {b['map50_std']:.3f} | "
                         f"{b['map50_mean'] - a['map50_mean']:+.3f} |")
        full = sc[max(sc)]["map50_mean"]
        match = [f for f in sorted(sp) if sp[f]["map50_mean"] >= full]
        lines.append("")
        if match:
            f = match[0]
            lines.append(f"Smallest labelled set where the pretrained model matches or beats the "
                         f"from-scratch model trained on all {sc[max(sc)]['n_images']} labelled images "
                         f"(mean over seeds): **{sp[f]['n_images']} images ({f:.0%})**.")
        else:
            lines.append("The pretrained model does not reach the from-scratch 100% mAP at any smaller fraction.")
        lines.append("")

    # quantisation / latency -----------------------------------------------------
    bench = _load(results / "bench.json")
    if bench:
        chart_quantization(bench, results / "quantization.png")
        mi = bench["machine"]
        base = next(m for m in bench["models"] if m["name"] == "fp32")
        threads = [d["threads"] for d in base["latency"]]
        lines += ["## 3. Export, quantisation and CPU latency", "",
                  f"Machine: {mi.get('cpu', mi['machine'])}, {mi['platform']}, onnxruntime "
                  f"{mi['onnxruntime']} (CPU execution provider). Batch 1, "
                  f"{base['latency'][0]['iters']} timed runs after warm-up, input "
                  f"1x1x128x128, accuracy on {bench['n_test_images']} target-test images. "
                  "Latency is `session.run` only; `e2e` adds numpy peak-picking/decoding.", "",
                  "![quantization](quantization.png)", "",
                  "| Model | Size (KB) | mAP@0.5 | Δ vs FP32 | mAP@0.5:0.95 | "
                  + " | ".join(f"{t}T p50 / p99 (ms)" for t in threads) + " | 1T e2e p50 (ms) |",
                  "|---|---|---|---|---|" + "---|" * len(threads) + "---|"]
        for m in bench["models"]:
            lat = " | ".join(f"{d['p50_ms']:.3f} / {d['p99_ms']:.3f}" for d in m["latency"])
            lines.append(f"| {m['name']} | {m['size_kb']:.0f} | {m['map50']:.3f} | "
                         f"{m['map50'] - base['map50']:+.3f} | {m['map50_95']:.3f} | {lat} | "
                         f"{m['latency'][0]['e2e_p50_ms']:.3f} |")
        lines += ["", "Recipes:", ""]
        for m in bench["models"]:
            if m.get("recipe"):
                lines.append(f"* `{m['name']}`: {m['recipe']['description']}")
        lines.append("")
        if bench.get("scaling"):
            lines += ["### Latency vs. input resolution", "",
                      "Same weights, exported at a larger input (frames tiled from test images). "
                      "Latency only.", "",
                      "| Model | Input | " + " | ".join(f"{t}T p50 (ms)" for t in threads) + " |",
                      "|---|---|" + "---|" * len(threads)]
            lines.append("| fp32 | 128 | " + " | ".join(f"{d['p50_ms']:.3f}" for d in base["latency"]) + " |")
            for s in bench["scaling"]:
                lines.append(f"| {s['name'].rsplit('_', 1)[0]} | {s['image_size']} | "
                             + " | ".join(f"{d['p50_ms']:.3f}" for d in s["latency"]) + " |")
            lines.append("")
        if bench.get("calib_study"):
            lines += ["### Calibration data (recipe `int8_pc_minmax`)", "",
                      "| Calibration images from | 8 | 32 | 128 | 512 |", "|---|---|---|---|---|"]
            for dom in ("target", "source"):
                rows = sorted((r for r in bench["calib_study"] if r["domain"] == dom), key=lambda r: r["n_calib"])
                lines.append(f"| {dom} domain | " + " | ".join(f"{r['map50']:.3f}" for r in rows) + " |")
            lines += ["", f"(FP32 reference: {base['map50']:.3f} mAP@0.5.)", ""]

    qat = _load(results / "qat.json")
    if qat:
        lines += ["### Quantisation-aware fine-tuning", "", qat.get("summary_md", ""), ""]

    # images -----------------------------------------------------------------------
    chart_samples(data_dir, results / "samples.png")
    if (results / "samples.png").exists():
        lines += ["## Samples", "",
                  "Top row: source (synthetic training) domain. Bottom row: target domain. Box colours: "
                  "blue = satellite, orange = debris, green = rocket body.", "",
                  "![samples](samples.png)", ""]
    legend = chart_predictions(data_dir, runs / "onnx", results / "predictions.png")
    if legend:
        lines += ["Target-test predictions. Rows: " + ", ".join(legend) + ".", "",
                  "![predictions](predictions.png)", ""]

    path = results / "report.md"
    path.write_text("\n".join(lines))
    return path
