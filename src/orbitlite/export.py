"""PyTorch -> ONNX export (BN folded, sigmoid included, static batch-1 shape)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import onnx
import torch

from .model import DeployModel, OrbitNet, fuse_for_inference

INPUT_NAME = "image"
OUTPUT_NAMES = ["heatmap", "wh", "offset"]
OPSET = 17


def export_onnx(model: OrbitNet, path: str | Path, image_size: int = 128, batch: int = 1) -> Path:
    """Export a deployable graph: input (B,1,H,W) float32 in [0,1]; outputs
    heatmap (B,C,H/4,W/4) probabilities, wh and offset (B,2,H/4,W/4)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deploy = DeployModel(fuse_for_inference(model.cpu())).eval()
    dummy = torch.rand(batch, 1, image_size, image_size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            deploy,
            (dummy,),
            str(path),
            input_names=[INPUT_NAME],
            output_names=OUTPUT_NAMES,
            opset_version=OPSET,
            dynamo=False,
        )
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    m.producer_name = "orbitlite"
    onnx.save(m, str(path))
    return path


def torch_reference(model: OrbitNet, x: np.ndarray) -> list[np.ndarray]:
    """Outputs of the *unfused* eval-mode PyTorch model, for parity checks."""
    deploy = DeployModel(model.cpu().eval()).eval()
    with torch.no_grad():
        return [o.numpy() for o in deploy(torch.from_numpy(x))]
