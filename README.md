# orbitlite

A small, reproducible pipeline for an on-orbit object detector:
**procedural synthetic data → train → export → quantize → benchmark**.

It detects satellites, debris and rocket bodies in single-channel 128×128
frames with a 0.35 M-parameter anchor-free detector. It measures two things:
how much synthetic pretraining reduces the number of labelled "real" images
you need, and what INT8 quantization costs in accuracy and gains in size and
latency on a CPU. Everything is generated locally. There are no dataset or
weight downloads.

This is a generic space-domain-awareness / debris-detection demo. The "real"
domain is also synthetic; see [Caveats](#caveats).

![samples](results/samples.png)

*Top: synthetic training domain. Bottom: the held-out "target" domain. Blue =
satellite, orange = debris, green = rocket body.*

## Pipeline

```mermaid
flowchart LR
    A[generate<br/>procedural renderer<br/>source + target domains] --> B[train<br/>synthetic pretraining<br/>PyTorch / MPS]
    B --> C[experiment<br/>k% labelled target data<br/>scratch vs. synthetic init]
    C --> D[export<br/>BN-folded ONNX]
    D --> E[quantize<br/>FP16, INT8 PTQ recipes, QAT]
    E --> F[bench<br/>mAP + p50/p99 latency<br/>onnxruntime CPU, 1 and 4 threads]
    F --> G[report<br/>results/report.md + charts]
```

| Stage | Module | What it does |
|---|---|---|
| generate | `synth.py`, `data.py` | Renders spacecraft-like objects (bus, solar arrays, antennas, dishes), rocket bodies and debris fragments with random pose, scale, sun direction and terminator shading, over star fields, the Earth limb or the Earth, then applies a sensor model (PSF, motion smear, vignetting, shot and read noise, hot pixels, gamma, 8-bit). Deterministic per `(seed, index)`. |
| train | `model.py`, `centernet.py`, `train.py` | CenterNet-style detector (MobileNetV2-like backbone, 2-level FPN, heads at stride 4). Focal loss on a per-class centre heatmap, L1 on size and offset. On-device dihedral and photometric augmentation. |
| experiment | `experiment.py` | Data-efficiency sweep, 3 arms × 7 labelled-set sizes × 3 seeds. |
| export | `export.py` | BN folding, ONNX opset 17, static 1×1×128×128 input (plus a 512×512 copy for the resolution study). |
| quantize | `quantize.py`, `qat.py` | FP16 conversion, onnxruntime static INT8 (QDQ) with per-tensor / per-channel weights and min-max / percentile / entropy calibration, QAT. |
| bench | `bench.py` | mAP on the target test set, batch-1 latency with thread limits, interleaved measurement rounds. |
| report | `report.py` | Writes [`results/report.md`](results/report.md) and the charts from the JSON results. |
| — | `trt.py` | Optional TensorRT build + benchmark; skips cleanly when TensorRT is not installed. |
| — | `metrics.py` | VOC-style AP / mAP, unit-tested against hand-computed cases. |

## Quick start

Python ≥ 3.10 with `torch`, `onnx`, `onnxruntime`, `numpy`, `pillow`,
`matplotlib` (see `pyproject.toml`).

```bash
pip install -e ".[dev]"          # or: PYTHONPATH=src python -m orbitlite ...
make test                        # unit tests
make quick                       # end-to-end smoke run on tiny data (~2 min), writes quick/
make all                         # full pipeline; reproduces results/ (~2.5 h here, see below)
```

Individual stages:

```bash
orbitlite generate --profile full                       # data/*.npz
orbitlite train --train data/source_train.npz --out runs/pretrain.pt --steps 10000
make pilot                                              # lr selection on a validation split
orbitlite experiment --jobs 3                           # results/data_efficiency.json
orbitlite export --ckpt runs/finetune/synthetic_finetune_f1_s0.pt
orbitlite quantize --study                              # runs/onnx/*.onnx
orbitlite qat --control
orbitlite bench --threads 1 4                           # results/bench.json
orbitlite report                                        # results/report.md + PNGs
orbitlite trt --onnx runs/onnx/int8_pc_minmax.onnx --int8   # only on a TensorRT machine
```

## Results

All numbers below were measured on an Apple M5 Max (18 CPU cores, 128 GB;
training on the GPU via PyTorch MPS, inference on the CPU via onnxruntime
1.32). They are copied from [`results/report.md`](results/report.md), which
`make report` generates from the JSON files next to it. Accuracy is mAP@0.5 on
1,000 held-out target-domain test images (1,063 objects).

### Synthetic pretraining and labelled-data needs

![data efficiency](results/data_efficiency.png)

| Training | Labelled target images | mAP@0.5 (mean ± std, 3 seeds) |
|---|---|---|
| Synthetic only, no target labels | 0 | 0.459 |
| From scratch on target labels | 2,000 | 0.474 ± 0.009 |
| Synthetic pretrain, fine-tune on target + synthetic mix | **20** | **0.512 ± 0.010** |
| Synthetic pretrain, fine-tune on target | 20 | 0.445 ± 0.040 |
| Synthetic pretrain, fine-tune on target | 40 | 0.499 ± 0.024 |
| Synthetic pretrain, fine-tune on target | 2,000 | 0.566 ± 0.001 |
| Reference: from scratch on target labels | 20,000 | 0.578 (1 run) |

* With synthetic pretraining, 20 labelled target images (1%) beat a model
  trained from scratch on all 2,000 (0.512 vs. 0.474). Fine-tuning on target
  images alone needs 40 (2%) to match it.
* This survived re-tuning. An earlier version of these results picked every
  arm's learning rate at the edge of its search grid. Widening the grid
  moved scratch from 1.6e-2 to 6.4e-2 and target-only fine-tuning from
  6.25e-5 to 1.5625e-5, and the mixed arm kept 6.25e-5. The from-scratch
  baseline barely moved (0.476 → 0.474 at 2,000 images). Target-only
  fine-tuning improved a lot at small sizes (20 images: 0.356 → 0.445;
  100: 0.482 → 0.546), so it now needs 40 images instead of 100 to match
  the baseline.
* The synthetic model with no target labels at all (0.459) is close to the
  2,000-image from-scratch model. It is 0.12 below a model trained on 20,000
  target labels, which is the measured domain gap. The same synthetic model
  scores 0.653 on synthetic test data; part of the difference is that the
  target domain is harder, not only different.
* Mixing synthetic images into every fine-tuning batch helps only with
  very few labels (20 and 40 images: 0.512 and 0.525 vs. 0.445 and 0.499).
  From 100 images up, fine-tuning on target images alone is as good or
  better (0.546 vs. 0.541 at 100, 0.566 vs. 0.558 at 2,000). Before
  re-tuning, the mixed arm looked better up to 500 labels. Most of that
  advantage came from the target-only arm's learning rate being too high.
  With 20 images, target-only fine-tuning still ends slightly below no
  fine-tuning (0.445 ± 0.040 vs. 0.459). Its selected rate is so low that
  the model moves little from the synthetic weights.
* Cost: `make all` should take about two and a half hours on this machine
  (estimated from the stage timings; not timed end to end since the pilot
  grew). Most of it is the 63-run sweep (about 67 min, three runs in parallel
  on one GPU) and the 52-run learning-rate pilot (about an hour). Synthetic pretraining
  took 5.4 min; rendering all 44,000 images (including the 20,000-image
  reference set) takes seconds.
* Protocol: same steps (3,000), batch size, schedule and augmentation for
  every run; nested labelled subsets per seed; one learning rate per arm,
  chosen on a validation split carved from the target pool, never the test
  set. Each selected rate is interior to its grid (a worse value on both
  sides; appendix of [`results/report.md`](results/report.md)).

### Export, quantization and latency

Deployed model: synthetic pretrain + fine-tune on all 2,000 target images
(seed 0, lr 1.5625e-5). Batch 1, input 1×1×128×128, 1,500 timed runs per
setting in three interleaved rounds. "1T"/"4T" = onnxruntime limited to 1 or
4 intra-op threads. Load average (1/5/15 min) was 1.47/2.37/4.82 before the
benchmark and 2.01/2.03/3.81 after. An earlier run at higher load
(2.39/5.12/7.51) gave identical accuracy, but INT8 p50s up to 0.13 ms and
p99s up to 0.38 ms higher (FP32 p50s within 0.02 ms). It was discarded in
favour of this one.

![quantization](results/quantization.png)

| Model | Size | mAP@0.5 | Δ vs FP32 [95% CI] | 1T p50 / p99 | 4T p50 / p99 |
|---|---|---|---|---|---|
| FP32 | 1,378 KB | 0.566 | — | 1.09 / 1.11 ms | 0.69 / 0.71 ms |
| FP16 (weights) | 702 KB | 0.566 | −0.000 [−0.000, +0.000] | 1.09 / 1.11 ms | 0.69 / 0.71 ms |
| INT8 per-channel, min-max | 461 KB | 0.558 | −0.008 [−0.019, −0.002] | 1.12 / 1.16 ms | 0.43 / 0.45 ms |
| INT8 per-tensor, min-max | 420 KB | 0.558 | −0.007 [−0.019, −0.002] | 1.12 / 1.15 ms | 0.43 / 0.45 ms |
| INT8 per-channel, min-max, FP32 output convs | 459 KB | 0.564 | −0.002 [−0.008, +0.004] | 1.15 / 1.18 ms | 0.45 / 0.47 ms |
| INT8 per-channel, entropy | 461 KB | **0.169** | −0.397 [−0.426, −0.369] | 1.12 / 1.15 ms | 0.44 / 0.45 ms |
| INT8 after QAT | 461 KB | 0.568 | +0.002 [−0.014, +0.011] | 1.12 / 1.15 ms | 0.44 / 0.47 ms |

The full table (11 variants, per-class AP, mAP@0.5:0.95, end-to-end time
including decoding, the calibration study and a 512×512 resolution run) is in
[`results/report.md`](results/report.md). The main findings:

* **INT8 costs a little accuracy here, mostly in the output layers.**
  Per-channel min-max INT8 loses 0.008 mAP (1.4% relative), and the 95%
  interval [−0.019, −0.002] excludes zero. It does so at a third of the file
  size. With the earlier, less well-tuned checkpoint the loss was 0.003, with
  an interval that included zero, and this README called INT8 "free". That no
  longer holds. Keeping the output convolutions and sigmoid in FP32 brings
  the loss back to 0.002 (interval includes zero) for 0.02–0.03 ms more
  latency. Percentile calibration is in between (−0.005 [−0.014, −0.001]).
* **INT8 helps latency only with threads.** At 4 threads INT8 is 1.6× faster
  than FP32 (0.43 vs. 0.69 ms). On a single thread it is slightly *slower*
  (1.12 vs. 1.09 ms), and at 512×512 likewise (17.4 vs. 14.7 ms on 1 thread;
  5.5 vs. 8.0 ms on 4). The onnxruntime profiler shows why: at 512×512 the
  INT8 depthwise convolutions take 1.0 ms vs. 4.4 ms in FP32, but the dense
  INT8 convolutions take 15.4 ms vs. 8.2 ms, and the stride-4 neck and heads
  (3×3, 64 channels) are dense. The balance depends on the CPU's SIMD and
  integer dot-product support and on the runtime's kernels; on an embedded
  Cortex-A board it may well differ. The Linux run below shows how much.
* **On Linux/aarch64 the picture flips.** This run was measured on the
  *previous* checkpoint (`runs/finetune_lr_v1`, fine-tuned with lr 6.25e-5).
  It has the same architecture and graph, so latency should carry over, but
  it was not repeated for the current model. Those ONNX files, the test set,
  the bench command and onnxruntime 1.32 were run in a Linux arm64 container
  (a 6-vCPU VM on the same machine;
  [`results/bench-linux-arm64.json`](results/bench-linux-arm64.json)). mAP
  was identical to the macOS run of the same files, but FP32 is much slower
  there and INT8 wins at every thread count:

  | Linux aarch64, previous checkpoint | FP32 | INT8 per-channel, min-max | Speedup |
  |---|---|---|---|
  | 1T p50 / p99 | 8.43 / 13.92 ms | 3.52 / 4.26 ms | 2.4× |
  | 4T p50 / p99 | 2.98 / 4.03 ms | 1.16 / 1.69 ms | 2.6× |

  At 512×512 the dense convolutions take 154 ms in FP32 and 48 ms in INT8,
  the reverse of macOS. The likely cause is that the macOS onnxruntime build
  reaches faster FP32 GEMM kernels than the Linux arm64 build; this was not
  isolated further. The lesson stands either way: benchmark on the target OS
  and runtime build, not just the target ISA.
* **FP16 is a storage format on this path.** For this graph, onnxruntime's CPU
  provider inserts casts around the FP16 convolutions and constant-folds the
  weights back to FP32 (visible in the optimized graph): half the file size,
  identical latency and the same mAP. FP16 pays off on GPUs/TensorRT, not here.
* **QAT did not beat its control.** Both runs fine-tune the deployed model
  for 1,000 more steps; only the QAT run uses fake quantization. Each run's
  INT8 model ends close to its own float weights: −0.003 with QAT, +0.001
  without. That is much less than the 0.008 lost by plain PTQ. So extra
  fine-tuning closed the INT8 gap here, and fake quantization added nothing
  on top. Why plain fine-tuning helps INT8 was not isolated. It also raised
  the float model (0.566 → 0.570–0.571).

## Design decisions

**Anchor-free, CenterNet-style head.** Objects range from ~4 px debris to
~40 px spacecraft, with aspect ratios up to about 5:1 (rocket bodies, solar
arrays seen edge-on). Anchors would have to be tuned to that distribution and
need NMS on the device. A per-class centre heatmap with size/offset regression
needs neither: "NMS" is a 3×3 max-pool peak pick in a few lines of numpy.
Heatmap targets use TTFNet's elliptical Gaussians (σ proportional to box width
and height), which suit long, thin boxes better than CenterNet's IoU-derived
radius and vectorise cleanly.

**A graph every backend can run.** Backbone and neck use only Conv, ReLU, Add
and nearest-neighbour Resize, and BatchNorm is folded before export. The
exported graph has five compute op types (Conv, Relu, Add, Resize, Sigmoid),
all of which onnxruntime, TensorRT and typical NPU toolchains quantize natively. ReLU (not SiLU/hard-swish) keeps
activations one-sided, which suits UINT8. The network is fully convolutional,
so the same weights run at 512×512.

**Rotation augmentation is free in orbit.** There is no "up", so all eight
dihedral transforms (rotations by 90° × flip) preserve labels. They are applied
per sample on the GPU with one gather.

**Labels follow the sensor, not the geometry.** The renderer draws the
optics/sensor parameters first and predicts each object's per-pixel SNR after
blur, vignetting and noise. Objects that would be invisible in the final frame
are not drawn, and boxes are fitted to the pixels that stand out. An earlier
version boxed the full geometry, including unlit solar arrays against black
sky; that label noise capped mAP for every model and made comparisons murky.

**Static INT8 in QDQ format.** One artefact serves onnxruntime (which fuses
QuantizeLinear/DequantizeLinear pairs into integer `QLinearConv`) and TensorRT
(which treats QDQ as explicit quantization and uses the stored scales, so no
TensorRT calibrator is needed). Weights are symmetric INT8, activations
asymmetric UINT8 (onnxruntime's U8S8 path); a symmetric-INT8-activation (S8S8)
variant is benchmarked alongside.

**Why per-channel weights.** After BN folding, each output channel's weight
range is scaled by that channel's BN factor, so ranges can differ a lot, most
of all in depthwise 3×3 layers where every channel is its own filter. One
per-tensor scale is set by the largest channel, and small channels collapse
to a few levels. Per-channel scales cost nothing at inference (they fold into
the requantization multiplier). Per-tensor is kept as the ablation; for this
particular model it turned out not to matter (below).

**Calibration choices.** Activation ranges are calibrated on unlabelled
target-domain frames (calibration needs no labels, so this is cheap in
practice). Min-max is the default: in a frame that is mostly dark sky the
signal of interest — a few bright object pixels — lives in the tail of each
activation distribution, which is exactly what clipping-based calibration
trades away. Percentile (99.999th) clips little; entropy clips a lot (below).
The calibration study varies the number of frames and whether they come from
the target or the synthetic domain.

**What breaks under INT8.** Entropy (KL) calibration. It picks clipping
thresholds that minimise the information lost for the *bulk* of each
activation histogram. In these frames the bulk is dark sky and the objects
are the tail, so it clipped the backbone activations to a median of 1/4 of
their observed range (as little as 1/8) and the heatmap output from 0.82 to
0.21 — every confident detection saturated at the same score, so the ranking
that AP depends on was lost. mAP fell from 0.566 to 0.169. Keeping the output
layers in FP32 recovers part of it (0.396); the rest is the clipped backbone.
Percentile (99.999th) and min-max calibration lose under 0.01 (above). Two
smaller points from the calibration study: 8 target calibration frames cost
0.047 mAP, 32 or more are enough; and calibrating on synthetic frames worked
about as well as on target frames for this model (0.560–0.564 vs.
0.519–0.567).

One onnxruntime detail: `quantize_static` does not pass histogram-size options
to the entropy calibrator, whose defaults (128 histogram bins, 128 quantized
bins) leave the full range as the only candidate threshold. Entropy
calibration then silently produces a model byte-identical to min-max.
`quantize.py` patches the calibrator factory to use a 2,048-bin histogram, and
a test checks the two recipes differ.

**Per-tensor vs. per-channel, measured.** In this model per-tensor weights did
not hurt (0.558 vs. 0.558). The weight statistics explain why:
after BN folding the median ratio of largest to smallest per-channel range is
4.5 (10.0 in depthwise layers), and only 0.1% of channels fall below 1/16 of
their layer's maximum. Per-channel stays the default because it costs nothing
and models with wider spreads exist; it is not what made INT8 work here.

## TensorRT / Jetson path

`orbitlite trt` (`src/orbitlite/trt.py`) builds a TensorRT engine from the
exported ONNX (FP16, or INT8 from the QDQ model) and times `execute_async_v3`
with CUDA events. Equivalent `trtexec` commands:

```bash
trtexec --onnx=runs/onnx/fp32.onnx --fp16 --saveEngine=fp16.plan
trtexec --onnx=runs/onnx/int8_pc_minmax.onnx --int8 --fp16 --saveEngine=int8.plan
```

The reference machine has no NVIDIA GPU, so this path is untested here and the
repository reports **no TensorRT numbers**. The command exits 0 with a message
when `tensorrt` is not importable.

## Caveats

* **The target domain is not real imagery.** It is a second synthetic domain
  with effects the training domain never shows (MLI foil texture, solar-cell
  grids, specular glints, column fixed-pattern noise, vignetting, stray light,
  a ring PSF, JPEG compression, a different size and class mix). It makes a
  domain gap measurable and the pipeline testable end to end. It does not show
  how large the gap to a real sensor would be, and the transfer numbers here
  should not be read as a prediction for real data.
* **Single frames.** Small debris and stars are both near-point sources; a
  real system would use motion across frames. Debris AP is the lowest of the
  three classes for every FP32 model, and part of that is this ambiguity.
* **CPU latency on an Apple M5 Max is not embedded latency.** The thread limit
  emulates a small core budget, not a small core. Absolute numbers on a
  Cortex-A-class board are likely several times higher, and the INT8 vs FP32
  ratio depends heavily on the CPU's integer dot-product support and the
  runtime build: on the same chip it is 1.6× at 4 threads under macOS and
  2.6× under Linux/aarch64 in a VM (the latter measured on the previous
  checkpoint). Neither is a measurement on a real board.
* **Latency is noisy on a shared machine.** Measurements interleave models in
  several rounds and record the load average before and after (see
  `results/bench.json`), but other processes were running.
* **Small scale.** 128×128 inputs, three classes, one architecture, three
  seeds per point, one test set. Learning rates were selected on a
  validation split with one seed, and each arm uses one rate for every
  labelled-set size. The selected rates are interior to the searched grids,
  but the curves are flat near the optimum. For scratch, 1.6e-2 to 6.4e-2
  are within 0.004 validation mAP of each other. The two pilot sizes also
  disagree. Both fine-tuning arms prefer lower rates on the small set and
  higher ones on the full set, and scratch shows the reverse. A per-size
  learning rate would probably help every arm somewhat. In
  particular it might lift target-only fine-tuning at 20 images above the
  no-fine-tuning point. From-scratch training was below both pretrained
  arms at every rate tried, at both pilot sizes.

## Repository layout

```
src/orbitlite/     library + CLI (python -m orbitlite)
tests/             pytest suite (generator, metrics, encode/decode, export parity, quantization, CLI)
results/           committed outputs: report.md, *.json, *.png
Makefile           make all / quick / test / lint
.github/workflows  CI: ruff, pytest, `make quick` on CPU
```

`data/`, `runs/` and `*.onnx` are generated and git-ignored.

## License

Apache-2.0. See [LICENSE](LICENSE).
