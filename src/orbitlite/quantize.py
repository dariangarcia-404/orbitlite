"""FP16 conversion and INT8 post-training static quantisation with onnxruntime.

INT8 models use the QDQ format (QuantizeLinear/DequantizeLinear pairs around
each quantised op). That is what onnxruntime's CPU kernels fuse into integer
QLinearConv, and also what TensorRT consumes for "explicit" INT8, so one
artefact serves both paths.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from .export import INPUT_NAME


class ImageReader(CalibrationDataReader):
    """Feeds uint8 (N, H, W) images one at a time as (1, 1, H, W) float32 in [0, 1]."""

    def __init__(self, images: np.ndarray):
        self.images = images
        self.i = 0

    def get_next(self) -> dict | None:
        if self.i >= len(self.images):
            return None
        x = self.images[self.i][None, None].astype(np.float32) / 255.0
        self.i += 1
        return {INPUT_NAME: x}

    def rewind(self) -> None:
        self.i = 0


@dataclass
class QuantRecipe:
    name: str
    per_channel: bool = True
    method: str = "minmax"  # minmax | percentile | entropy
    percentile: float = 99.999
    exclude_heads: bool = False  # keep the final 1x1 conv of each head + sigmoid in float
    description: str = ""
    extra: dict = field(default_factory=dict)


RECIPES = [
    QuantRecipe("int8_pt_minmax", per_channel=False, method="minmax",
                description="per-tensor weights, min/max calibration"),
    QuantRecipe("int8_pc_minmax", per_channel=True, method="minmax",
                description="per-channel weights, min/max calibration"),
    QuantRecipe("int8_pc_pctl", per_channel=True, method="percentile",
                description="per-channel weights, 99.999th-percentile calibration"),
    QuantRecipe("int8_pc_entropy", per_channel=True, method="entropy",
                description="per-channel weights, entropy (KL) calibration"),
    QuantRecipe("int8_pc_minmax_fphead", per_channel=True, method="minmax", exclude_heads=True,
                description="per-channel, min/max, output convs + sigmoid left in FP32"),
]
RECIPES_BY_NAME = {r.name: r for r in RECIPES}

_METHODS = {
    "minmax": CalibrationMethod.MinMax,
    "percentile": CalibrationMethod.Percentile,
    "entropy": CalibrationMethod.Entropy,
}


def head_output_nodes(model_path: str | Path) -> list[str]:
    """Names of the nodes producing the graph outputs, plus the conv feeding the
    sigmoid -- i.e. the last layer of each head."""
    m = onnx.load(str(model_path))
    outputs = {o.name for o in m.graph.output}
    producers = {o: n for n in m.graph.node for o in n.output}
    names = []
    for out in outputs:
        node = producers[out]
        while node.op_type in ("Identity",):
            node = producers[node.input[0]]
        names.append(node.name)
        if node.op_type == "Sigmoid":
            names.append(producers[node.input[0]].name)
    return names


def preprocess(fp32_path: str | Path, out_path: str | Path) -> Path:
    """Shape inference + graph optimisation recommended before static quantisation."""
    quant_pre_process(str(fp32_path), str(out_path), skip_symbolic_shape=True)
    return Path(out_path)


def quantize_int8(
    fp32_path: str | Path, out_path: str | Path, calib_images: np.ndarray, recipe: QuantRecipe
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pre = out_path.with_name(out_path.stem + ".pre.onnx")
    preprocess(fp32_path, pre)
    extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
    if recipe.method == "percentile":
        extra["CalibPercentile"] = recipe.percentile
    extra.update(recipe.extra)
    excluded = head_output_nodes(pre) if recipe.exclude_heads else []
    logging.getLogger().setLevel(logging.WARNING)
    quantize_static(
        str(pre),
        str(out_path),
        ImageReader(calib_images),
        quant_format=QuantFormat.QDQ,
        per_channel=recipe.per_channel,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=_METHODS[recipe.method],
        nodes_to_exclude=excluded,
        extra_options=extra,
    )
    pre.unlink(missing_ok=True)
    return out_path


def convert_fp16(fp32_path: str | Path, out_path: str | Path) -> Path:
    """Weights and activations in FP16; graph inputs/outputs stay FP32."""
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m = onnx.load(str(fp32_path))
    m16 = convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, str(out_path))
    return Path(out_path)


def recipe_dict(recipe: QuantRecipe) -> dict:
    return asdict(recipe)
