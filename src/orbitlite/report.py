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
ARMS = ("scratch", "synthetic_finetune", "synthetic_mixed")
ARM_LABEL = {
    "scratch": "From scratch, target labels only",
    "synthetic_finetune": "Synthetic pretrain, fine-tune on target",
    "synthetic_mixed": "Synthetic pretrain, fine-tune on target + synthetic mix",
}
ARM_STYLE = {"scratch": (ORANGE, "s"), "synthetic_finetune": (AQUA, "^"), "synthetic_mixed": (BLUE, "o")}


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


def chart_data_efficiency(de: dict, out: Path, oracle: dict | None = None) -> None:
    import matplotlib.transforms as mtransforms

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=150)
    _style(ax)
    ends = []
    for arm in ARMS:
        color, marker = ARM_STYLE[arm]
        rows = [r for r in de["summary"] if r["arm"] == arm]
        if not rows:
            continue
        x = np.array([r["n_images"] for r in rows])
        m = np.array([r["map50_mean"] for r in rows])
        s = np.array([r["map50_std"] for r in rows])
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, m, color=color, linewidth=2, marker=marker, markersize=6, label=ARM_LABEL[arm])
        ends.append([x[-1], m[-1]])
    # end-of-line value labels, nudged apart so they never overlap
    ends.sort(key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.03)
    for (x_end, y_end), y_lab in zip(ends, ys):
        ax.annotate(
            f"{y_end:.2f}",
            (x_end, y_end),
            xytext=(x_end * 1.12, y_lab),
            textcoords="data",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xscale("log")
    xt = [r["n_images"] for r in de["summary"] if r["arm"] == "scratch"]
    ax.set_xticks(xt)
    ax.set_xticklabels([str(v) for v in xt])
    ax.minorticks_off()
    ax.set_xlim(xt[0] / 1.25, xt[-1] * 1.5)
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    zero = de["synthetic_only"]["map50"]
    ax.axhline(zero, color=GREY, linestyle="--", linewidth=1.2)
    ax.text(
        0.99,
        zero - 0.012,
        f"synthetic model, no target labels: {zero:.2f}",
        transform=trans,
        ha="right",
        va="top",
        fontsize=8.5,
        color=INK2,
    )
    if oracle:
        o = oracle["map50"]
        ax.axhline(o, color=INK2, linestyle=":", linewidth=1.2)
        ax.text(
            0.01,
            o + 0.012,
            f"reference: from scratch on {oracle['n_images']:,} labelled target images: {o:.2f}",
            transform=trans,
            ha="left",
            va="bottom",
            fontsize=8.5,
            color=INK2,
        )
    ax.set_xlabel("Labelled target-domain training images (log scale)", color=INK2)
    ax.set_ylabel("mAP@0.5 on held-out target test set", color=INK2)
    top = max([r["map50_mean"] + r["map50_std"] for r in de["summary"]] + [oracle["map50"] if oracle else 0])
    ax.set_ylim(0, min(1.0, top + 0.08))
    n_seeds = de["summary"][0]["n_seeds"]
    ax.set_title(
        f"Data efficiency (mean ± std over {n_seeds} seed{'s' if n_seeds > 1 else ''})",
        color=INK,
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def chart_quantization(bench: dict, out: Path) -> None:
    models = bench["models"]
    names = [m["name"] for m in models]
    y = np.arange(len(names))[::-1]
    panels = [("mAP@0.5 (target test)", [m["map50"] for m in models], "{:.3f}")]
    for i, d in enumerate(models[0]["latency"]):
        panels.append(
            (
                f"Latency p50, {d['threads']} thread{'s' if d['threads'] > 1 else ''} (ms)",
                [m["latency"][i]["p50_ms"] for m in models],
                "{:.2f}",
            )
        )
    panels.append(("Model file size (KB)", [m["size_kb"] for m in models], "{:.0f}"))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.4 * len(panels) + 1.5, 0.42 * len(names) + 1.6), dpi=150, sharey=True
    )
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
    im = Image.fromarray(img).convert("RGB").resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for i, (b, lab) in enumerate(zip(boxes, labels)):
        if scores is not None and scores[i] < thr:
            continue
        d.rectangle(
            [b[0] * scale, b[1] * scale, b[2] * scale - 1, b[3] * scale - 1], outline=BOX_COLORS[int(lab)], width=2
        )
    return np.asarray(im)


def _grid(tiles: list[np.ndarray], cols: int, pad: int = 4) -> np.ndarray:
    h, w, _ = tiles[0].shape
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * (h + pad) - pad, cols * (w + pad) - pad, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * (h + pad) : r * (h + pad) + h, c * (w + pad) : c * (w + pad) + w] = t
    return out


def chart_samples(data_dir: Path, out: Path, n: int = 6) -> None:
    from .data import load

    rows = []
    for split in ("source_test", "target_test"):
        p = data_dir / f"{split}.npz"
        if not p.exists():
            return
        ds = load(p)
        idx = [i for i in range(len(ds)) if len(ds.boxes[i])][:n]
        rows.extend(_draw(ds.images[i], ds.boxes[i], ds.labels[i], scale=3) for i in idx)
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


def _delta(m: dict, base: dict) -> str:
    d = f"{m['map50'] - base['map50']:+.3f}"
    if "delta_ci95" in m:
        lo, hi = m["delta_ci95"]
        d += f" [{lo:+.3f}, {hi:+.3f}]"
    return d


def build_report(results: Path, data_dir: Path, runs: Path) -> Path:
    results.mkdir(parents=True, exist_ok=True)
    lines = [
        "# orbitlite results",
        "",
        "Generated by `orbitlite report` from the JSON files in this directory. "
        "Do not edit by hand; re-run `make all`.",
        "",
    ]

    # pretraining / domain gap -------------------------------------------------
    pre = _load(runs / "pretrain.json")
    if pre:
        summary = {
            "train_time_s": pre["train_time_s"],
            "config": pre["config"],
            "eval": pre.get("eval", {}),
            "final_loss": pre["history"][-1],
        }
        (results / "pretrain.json").write_text(json.dumps(summary, indent=2))
    pre = _load(results / "pretrain.json")
    if pre:
        lines += [
            "## 1. Synthetic pretraining and the domain gap",
            "",
            f"Trained on the source (synthetic) domain only: {pre['config']['steps']} steps, batch "
            f"{pre['config']['batch_size']}, {pre['train_time_s'] / 60:.1f} min.",
            "",
            f"| Evaluated on | mAP@0.5 | mAP@0.5:0.95 | AP@0.5 per class ({' / '.join(CLASSES)}) |",
            "|---|---|---|---|",
        ]
        for k, v in pre["eval"].items():
            lines.append(f"| {k} | {v['map50']:.3f} | {v['map50_95']:.3f} | {_fmt_ap(v['ap50'])} |")
        lines.append("")

    # reference model trained on many labelled target images -------------------
    orc = _load(runs / "oracle.json")
    if orc:
        n = orc["n_train_images"]
        (results / "oracle.json").write_text(
            json.dumps({"n_images": n, "steps": orc["config"]["steps"], **orc["eval"]["target_test"]}, indent=2)
        )
    oracle = _load(results / "oracle.json")
    if oracle:
        lines += [
            f"Reference upper bound: the same architecture trained from scratch on {oracle['n_images']:,} "
            f"labelled target-domain images ({oracle['steps']} steps) reaches mAP@0.5 "
            f"{oracle['map50']:.3f} (mAP@0.5:0.95 {oracle['map50_95']:.3f}, per class "
            f"{_fmt_ap(oracle['ap50'])}) on the target test set.",
            "",
        ]

    # data efficiency ----------------------------------------------------------
    de = _load(results / "data_efficiency.json")
    if de:
        chart_data_efficiency(de, results / "data_efficiency.png", oracle)
        cfg = de["config"]
        arms = [a for a in ARMS if any(r["arm"] == a for r in de["summary"])]
        lrs = ", ".join(f"{a} {cfg['lr'][a]:g}" for a in arms)
        lines += [
            "## 2. Data efficiency",
            "",
            f"Each run: {cfg['steps']} steps, batch {cfg['batch_size']}, cosine schedule, same "
            f"augmentation. Learning rates (chosen on a validation split): {lrs}. "
            f"Seeds: {list(cfg['seeds'])}. "
            f"Zero-label point (synthetic model, no fine-tuning): "
            f"mAP@0.5 = {de['synthetic_only']['map50']:.3f}.",
            "",
            "![data efficiency](data_efficiency.png)",
            "",
            "| Labelled target images | " + " | ".join(ARM_LABEL[a] for a in arms) + " |",
            "|---|" + "---|" * len(arms),
        ]
        by = {(r["arm"], r["fraction"]): r for r in de["summary"]}
        fracs = sorted({r["fraction"] for r in de["summary"]})
        for f in fracs:
            n = by[(arms[0], f)]["n_images"]
            cells = [f"{by[(a, f)]['map50_mean']:.3f} ± {by[(a, f)]['map50_std']:.3f}" for a in arms]
            lines.append(f"| {n} ({f:.0%}) | " + " | ".join(cells) + " |")
        lines.append("")
        full = by[("scratch", max(fracs))]
        for a in arms[1:]:
            match = [f for f in fracs if by[(a, f)]["map50_mean"] >= full["map50_mean"]]
            if match:
                lines.append(
                    f"* **{ARM_LABEL[a]}** matches the from-scratch model trained on all "
                    f"{full['n_images']} labelled images (mean mAP@0.5 {full['map50_mean']:.3f}) with "
                    f"**{by[(a, match[0])]['n_images']} labelled images ({match[0]:.0%})**."
                )
            else:
                lines.append(
                    f"* **{ARM_LABEL[a]}** does not reach the from-scratch 100% result at any "
                    "smaller labelled fraction."
                )
        lines.append("")

    # quantisation / latency -----------------------------------------------------
    bench = _load(results / "bench.json")
    if bench:
        chart_quantization(bench, results / "quantization.png")
        mi = bench["machine"]
        base = next(m for m in bench["models"] if m["name"] == "fp32")
        threads = [d["threads"] for d in base["latency"]]
        lines += [
            "## 3. Export, quantisation and CPU latency",
            "",
            f"Machine: {mi.get('cpu', mi['machine'])}, {mi['platform']}, onnxruntime "
            f"{mi['onnxruntime']} (CPU execution provider)"
            + (
                f"; load average (1/5/15 min) {'/'.join(f'{x:g}' for x in mi['load_avg_1_5_15'])} before and "
                f"{'/'.join(f'{x:g}' for x in mi['load_avg_after'])} after the benchmark"
                if mi.get("load_avg_1_5_15") and mi.get("load_avg_after")
                else ""
            )
            + ". Batch 1, "
            f"{base['latency'][0]['iters']} timed runs after warm-up, input "
            f"1x1x128x128, accuracy on {bench['n_test_images']} target-test images. "
            "Latency is `session.run` only; `e2e` adds numpy peak-picking/decoding. "
            "Δ CIs: paired bootstrap over test images.",
            "",
            "![quantization](quantization.png)",
            "",
            "| Model | Size (KB) | mAP@0.5 | Δ vs FP32 [95% CI] | AP@0.5 sat / deb / rb | mAP@0.5:0.95 | "
            + " | ".join(f"{t}T p50 / p99 (ms)" for t in threads)
            + " | 1T e2e p50 (ms) |",
            "|---|---|---|---|---|---|" + "---|" * len(threads) + "---|",
        ]
        for m in bench["models"]:
            lat = " | ".join(f"{d['p50_ms']:.3f} / {d['p99_ms']:.3f}" for d in m["latency"])
            lines.append(
                f"| {m['name']} | {m['size_kb']:.0f} | {m['map50']:.3f} | "
                f"{_delta(m, base)} | {_fmt_ap(m['ap50'])} | {m['map50_95']:.3f} | {lat} | "
                f"{m['latency'][0]['e2e_p50_ms']:.3f} |"
            )
        wr = bench.get("weight_ranges")
        if wr:
            lines += [
                "",
                f"Weight ranges of the BN-folded FP32 model: across its {wr['n_conv']} convolutions the "
                f"median ratio of largest to smallest per-output-channel max|w| is "
                f"{wr['median_max_over_min']:.1f} (depthwise layers: "
                f"{wr['median_max_over_min_depthwise']:.1f}); "
                f"{wr['frac_channels_below_1_16']:.1%} of all output channels have a range below 1/16 of "
                "their layer's maximum, i.e. would get at most ~8 of the 255 INT8 levels under a single "
                "per-tensor scale.",
            ]
        lines += ["", "Recipes:", ""]
        for m in bench["models"]:
            if m.get("recipe"):
                lines.append(f"* `{m['name']}`: {m['recipe']['description']}")
        lines.append("")
        if bench.get("qat_float"):
            byname = {m["name"]: m for m in bench["models"]}
            lines += [
                "### Quantisation-aware fine-tuning",
                "",
                "Both rows start from the deployed FP32 model and fine-tune it for the same number of steps on "
                "the same data; only the QAT row uses fake quantisation. Comparing each INT8 model with its own "
                "float weights isolates the quantisation loss from the effect of the extra fine-tuning.",
                "",
                "| Fine-tuning | FP32 mAP@0.5 | INT8 mAP@0.5 | INT8 − FP32 |",
                "|---|---|---|---|",
                f"| none (PTQ of the deployed model) | {base['map50']:.3f} | "
                f"{byname['int8_pc_minmax']['map50']:.3f} | "
                f"{byname['int8_pc_minmax']['map50'] - base['map50']:+.3f} |",
            ]
            for q in bench["qat_float"]:
                tag = q["name"].split("_", 1)[1]
                m = byname.get(f"int8_pc_minmax_{tag}")
                if m:
                    label = {"qat": "with fake quantisation (QAT)", "ftctrl": "without fake quantisation (control)"}
                    lines.append(
                        f"| {label.get(tag, tag)} | {q['map50']:.3f} | {m['map50']:.3f} | "
                        f"{m['map50'] - q['map50']:+.3f} |"
                    )
            lines.append("")
        if bench.get("scaling"):
            lines += [
                "### Latency vs. input resolution",
                "",
                "Same weights, exported at a larger input (frames tiled from test images). Latency only.",
                "",
                "| Model | Input | " + " | ".join(f"{t}T p50 (ms)" for t in threads) + " |",
                "|---|---|" + "---|" * len(threads),
            ]
            lines.append("| fp32 | 128 | " + " | ".join(f"{d['p50_ms']:.3f}" for d in base["latency"]) + " |")
            for s in sorted(bench["scaling"], key=lambda r: ["fp32", "fp16", "int8"].index(r["name"].split("_")[0])):
                lines.append(
                    f"| {s['name'].rsplit('_', 1)[0]} | {s['image_size']} | "
                    + " | ".join(f"{d['p50_ms']:.3f}" for d in s["latency"])
                    + " |"
                )
            lines.append("")
        if bench.get("op_profile"):
            prof = bench["op_profile"]
            names = list(prof)
            ops = sorted(
                {op for v in prof.values() for op in v}, key=lambda o: -max(v.get(o, 0) for v in prof.values())
            )
            lines += [
                "### Where the time goes (1 thread, onnxruntime profiler)",
                "",
                "| Operator | " + " | ".join(names) + " |",
                "|---|" + "---|" * len(names),
            ]
            for op in ops:
                cells = [f"{prof[n][op]:.2f} ms" if op in prof[n] else "—" for n in names]
                lines.append(f"| {op} | " + " | ".join(cells) + " |")
            lines.append("")
        er = bench.get("entropy_vs_minmax_ranges")
        if er:
            hm = er["outputs"].get("heatmap")
            lines += [
                "### Entropy vs. min-max calibration ranges",
                "",
                f"Entropy calibration narrows the internal activation ranges to a median of "
                f"{er['median_hi_ratio']:.2f}× (minimum {er['min_hi_ratio']:.2f}×) of the min-max ranges"
                + (f", and the heatmap output range from {hm['ref_hi']:.2f} to {hm['other_hi']:.2f}." if hm else "."),
                "",
            ]
        if bench.get("calib_study"):
            lines += [
                "### Calibration data (recipe `int8_pc_minmax`)",
                "",
                "| Calibration images from | 8 | 32 | 128 | 512 |",
                "|---|---|---|---|---|",
            ]
            for dom in ("target", "source"):
                rows = sorted((r for r in bench["calib_study"] if r["domain"] == dom), key=lambda r: r["n_calib"])
                lines.append(f"| {dom} domain | " + " | ".join(f"{r['map50']:.3f}" for r in rows) + " |")
            lines += ["", f"(FP32 reference: {base['map50']:.3f} mAP@0.5.)", ""]

    pilot = _load(results / "pilot.json")
    if pilot:
        from .experiment import lr_at_edge, select_lr

        chosen = select_lr(results / "pilot.json")
        edge = lr_at_edge(results / "pilot.json")
        where = (
            "For every arm the selected value is interior to its grid (it has a worse neighbour on both sides)."
            if not edge
            else "At the edge of the searched grid (the optimum may lie outside it): "
            + ", ".join(f"{a} {v:g}" for a, v in edge.items())
            + "."
        )
        sizes = sorted({r["n_images"] for r in pilot["summary"]})
        lines += [
            "## Appendix: learning-rate selection",
            "",
            f"Validation split: the last {pilot['config']['holdout']} images of the target pool (fixed "
            "permutation); training subsets are drawn from the rest. One seed. The learning rate with the "
            "best mean validation mAP@0.5 over both sizes (bold) was used for the data-efficiency runs. "
            + where,
            "",
            "| Arm | lr | " + " | ".join(f"val mAP@0.5, n={n}" for n in sizes) + " | mean |",
            "|---|---|" + "---|" * (len(sizes) + 1),
        ]
        rows: dict = {}
        for r in pilot["summary"]:
            rows.setdefault((r["arm"], r["lr"]), {})[r["n_images"]] = r["map50_mean"]
        for arm, lr in sorted(rows, key=lambda k: (ARMS.index(k[0]), k[1])):
            vals = rows[(arm, lr)]
            cells = [f"{vals[n]:.3f}" for n in sorted(vals)] + [f"{np.mean(list(vals.values())):.3f}"]
            lr_s = f"**{lr:g}**" if chosen.get(arm) == lr else f"{lr:g}"
            lines.append(f"| {arm} | {lr_s} | " + " | ".join(cells) + " |")
        lines.append("")

    # images -----------------------------------------------------------------------
    chart_samples(data_dir, results / "samples.png")
    if (results / "samples.png").exists():
        lines += [
            "## Samples",
            "",
            "Top row: source (synthetic training) domain. Bottom row: target domain. Box colours: "
            "blue = satellite, orange = debris, green = rocket body.",
            "",
            "![samples](samples.png)",
            "",
        ]
    legend = chart_predictions(data_dir, runs / "onnx", results / "predictions.png")
    if legend:
        lines += [
            "Target-test predictions. Rows: " + ", ".join(legend) + ".",
            "",
            "![predictions](predictions.png)",
            "",
        ]

    path = results / "report.md"
    path.write_text("\n".join(lines))
    return path
