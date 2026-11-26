import numpy as np
import onnx
import pytest

from orbitlite.bench import latency, make_session, predict_onnx, tile_images
from orbitlite.centernet import decode_numpy
from orbitlite.export import export_onnx, torch_reference
from orbitlite.quantize import (
    RECIPES_BY_NAME,
    convert_fp16,
    head_output_nodes,
    quantize_int8,
    weight_range_stats,
)


@pytest.fixture
def fp32(tmp_path, model):
    return export_onnx(model, tmp_path / "fp32.onnx")


def test_onnx_matches_pytorch(fp32, model, images):
    sess = make_session(fp32)
    x = images[:4, None].astype(np.float32) / 255.0
    for i in range(len(x)):
        onnx_out = sess.run(None, {"image": x[i : i + 1]})
        ref = torch_reference(model, x[i : i + 1])
        for a, b in zip(onnx_out, ref):
            np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-3)
        # same top detections after post-processing (an untrained model has many
        # near-tied low peaks, so only the head of the ranking is compared)
        da = decode_numpy(onnx_out[0][0], onnx_out[1][0], onnx_out[2][0], k=10)
        db = decode_numpy(ref[0][0], ref[1][0], ref[2][0], k=10)
        np.testing.assert_allclose(da[1], db[1], atol=1e-4)


def test_exported_graph_is_deployment_friendly(fp32):
    ops = {n.op_type for n in onnx.load(str(fp32)).graph.node}
    assert "BatchNormalization" not in ops  # folded before export
    assert ops <= {"Conv", "Relu", "Add", "Resize", "Sigmoid", "Identity", "Constant"}


def test_int8_and_fp16_pipeline(fp32, tmp_path, images):
    assert len(head_output_nodes(fp32)) == 4  # 3 output convs + sigmoid
    out16 = convert_fp16(fp32, tmp_path / "fp16.onnx")
    ref = make_session(fp32).run(None, {"image": images[:1, None].astype(np.float32) / 255})
    for name in ("int8_pc_minmax", "int8_pt_minmax", "int8_pc_minmax_fphead", "int8_pc_minmax_s8s8"):
        p = quantize_int8(fp32, tmp_path / f"{name}.onnx", images[:8], RECIPES_BY_NAME[name])
        ops = [n.op_type for n in onnx.load(str(p)).graph.node]
        assert "QuantizeLinear" in ops and "DequantizeLinear" in ops
        assert p.stat().st_size < 0.5 * fp32.stat().st_size
        out = make_session(p).run(None, {"image": images[:1, None].astype(np.float32) / 255})
        assert [o.shape for o in out] == [r.shape for r in ref]
        assert np.abs(out[0] - ref[0]).mean() < 0.05  # heatmap probabilities stay close
    assert out16.stat().st_size < 0.6 * fp32.stat().st_size
    preds = predict_onnx(make_session(out16), images[:2])
    assert len(preds) == 2
    lat = latency(fp32, images, threads=1, warmup=2, iters=5)
    assert lat["p50_ms"] > 0 and lat["p99_ms"] >= lat["p50_ms"]


def test_tile_images():
    imgs = np.arange(4 * 2 * 2, dtype=np.uint8).reshape(4, 2, 2)
    t = tile_images(imgs, 2)
    assert t.shape == (1, 4, 4)
    assert np.array_equal(t[0, :2, :2], imgs[0]) and np.array_equal(t[0, 2:, 2:], imgs[3])


def test_qat_wrappers_roundtrip(model):
    import torch

    from orbitlite.qat import FakeQuantConv, prepare_qat, strip_qat

    q = prepare_qat(model).train()
    assert any(isinstance(m, FakeQuantConv) for m in q.modules())
    x = torch.rand(2, 1, 64, 64)
    out = q(x)
    sum(o.sum() for o in out).backward()  # STE lets gradients through
    assert all(p.grad is not None for p in q.parameters())
    q.eval()
    with torch.no_grad():
        fq = q(x)
        plain = strip_qat(q)(x)
    assert not any(isinstance(m, FakeQuantConv) for m in strip_qat(q).modules())
    # fake-quantised and float outputs differ, but only by quantisation noise
    for a, b in zip(fq, plain):
        assert 0 < (a - b).abs().max() < 0.5 * b.abs().max() + 1


def test_weight_range_stats(fp32):
    st = weight_range_stats(fp32)
    assert st["n_conv"] == 33
    assert st["median_max_over_min"] >= 1.0
    assert 0.0 <= st["frac_channels_below_1_16"] <= 1.0
    assert any(layer["depthwise"] for layer in st["layers"])


def test_entropy_calibration_is_not_minmax(fp32, tmp_path, images):
    """Guards the onnxruntime workaround in quantize._entropy_bins."""
    a = quantize_int8(fp32, tmp_path / "mm.onnx", images[:8], RECIPES_BY_NAME["int8_pc_minmax"])
    b = quantize_int8(fp32, tmp_path / "ent.onnx", images[:8], RECIPES_BY_NAME["int8_pc_entropy"])
    assert a.read_bytes() != b.read_bytes()
