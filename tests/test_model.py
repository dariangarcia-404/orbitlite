import torch

from orbitlite.model import build_model, count_params, fuse_for_inference


def test_output_shapes():
    m = build_model().eval()
    hm, wh, off = m(torch.rand(2, 1, 128, 128))
    assert hm.shape == (2, 3, 32, 32) and wh.shape == off.shape == (2, 2, 32, 32)
    hm, _, _ = m(torch.rand(1, 1, 96, 160))  # fully convolutional
    assert hm.shape == (1, 3, 24, 40)


def test_small_enough_for_embedded():
    assert count_params(build_model()) < 1_000_000


def test_bn_fusion_is_exact(model):
    fused = fuse_for_inference(model)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules())
    x = torch.rand(2, 1, 128, 128)
    with torch.no_grad():
        for a, b in zip(model(x), fused(x)):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
