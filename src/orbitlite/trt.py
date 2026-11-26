"""Optional TensorRT path (e.g. NVIDIA Jetson). Not exercised on the reference
machine: it has no NVIDIA GPU, so no TensorRT numbers are reported anywhere.

The INT8 ONNX models produced by ``orbitlite quantize`` are in QDQ format, which
TensorRT treats as *explicit* quantisation: the scales computed by the
onnxruntime calibration are used as-is, no TensorRT calibrator is needed.

Equivalent command line, with the stock ``trtexec`` tool:

    trtexec --onnx=runs/onnx/fp32.onnx --fp16 --saveEngine=fp16.plan
    trtexec --onnx=runs/onnx/int8_pc_minmax.onnx --int8 --fp16 --saveEngine=int8.plan
"""

from __future__ import annotations

import json
from pathlib import Path


def main(onnx_path: str, out: str, int8: bool) -> int:
    try:
        import tensorrt as trt
        import torch
    except ImportError:
        print("tensorrt not installed -- skipping (this is expected on non-NVIDIA machines)")
        return 0
    if not torch.cuda.is_available():
        print("no CUDA device -- skipping")
        return 0

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        return 1
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    if int8:
        config.set_flag(trt.BuilderFlag.INT8)
    plan = builder.build_serialized_network(network, config)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()

    buffers = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        buffers[name] = torch.empty(shape, dtype=torch.float32, device="cuda")
        ctx.set_tensor_address(name, buffers[name].data_ptr())
    buffers["image"].uniform_()
    stream = torch.cuda.Stream()
    times = []
    for i in range(1100):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        ctx.execute_async_v3(stream.cuda_stream)
        end.record(stream)
        end.synchronize()
        if i >= 100:
            times.append(start.elapsed_time(end))
    times.sort()
    res = {
        "onnx": onnx_path,
        "int8": int8,
        "device": torch.cuda.get_device_name(),
        "p50_ms": times[len(times) // 2],
        "p99_ms": times[int(len(times) * 0.99)],
        "tensorrt": trt.__version__,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0
