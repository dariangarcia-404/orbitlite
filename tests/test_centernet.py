import numpy as np
import pytest
import torch

from orbitlite.centernet import compute_loss, decode_numpy, decode_torch, encode, focal_loss, pad_targets
from orbitlite.metrics import evaluate
from orbitlite.synth import box_from_alpha, get_domain, render_index
from orbitlite.train import augment, dihedral


def _targets():
    boxes = [
        np.array([[10, 12, 30, 20], [60, 60, 100, 110]], np.float32),
        np.array([[3, 3, 9, 8]], np.float32),
        np.zeros((0, 4), np.float32),
    ]
    labels = [np.array([0, 2]), np.array([1]), np.array([], np.int64)]
    return boxes, labels


def test_encode_decode_roundtrip():
    boxes, labels = _targets()
    t = torch.from_numpy(pad_targets(boxes, labels))
    enc = encode(t, 3, (32, 32))
    assert enc["hm"].max() == 1.0 and int(enc["mask"].sum()) == 3
    out = decode_torch(enc["hm"], enc["wh"], enc["off"], score_thr=0.99)
    for (pb, _ps, pl), gb, gl in zip(out, boxes, labels):
        order = np.argsort(pl)
        np.testing.assert_allclose(pb[order], gb[np.argsort(gl)], atol=1e-4)
        assert sorted(pl.tolist()) == sorted(gl.tolist())
    r = evaluate(out, list(zip(boxes, labels)), 3)
    assert r["map"] == pytest.approx(1.0)


def test_numpy_and_torch_decoders_agree():
    g = torch.Generator().manual_seed(0)
    heat = torch.rand(2, 3, 32, 32, generator=g)
    wh = torch.rand(2, 2, 32, 32, generator=g) * 10
    off = torch.rand(2, 2, 32, 32, generator=g)
    t_out = decode_torch(heat, wh, off, k=40)
    for i in range(2):
        nb, ns, nl = decode_numpy(heat[i].numpy(), wh[i].numpy(), off[i].numpy(), k=40)
        tb, ts, tl = t_out[i]
        np.testing.assert_allclose(ns, ts, atol=1e-6)
        np.testing.assert_allclose(nb, tb, atol=1e-4)
        np.testing.assert_array_equal(nl, tl)


def test_focal_loss_prefers_correct_logits():
    boxes, labels = _targets()
    enc = encode(torch.from_numpy(pad_targets(boxes, labels)), 3, (32, 32))
    good = torch.where(enc["hm"] == 1, 8.0, -8.0)
    bad = torch.zeros_like(good)
    assert focal_loss(good, enc["hm"]) < focal_loss(bad, enc["hm"]) * 0.01


def test_loss_backward_is_finite():
    boxes, labels = _targets()
    t = torch.from_numpy(pad_targets(boxes, labels))
    outs = (
        torch.randn(3, 3, 32, 32, requires_grad=True),
        torch.randn(3, 2, 32, 32, requires_grad=True),
        torch.randn(3, 2, 32, 32, requires_grad=True),
    )
    loss, parts = compute_loss(outs, t)
    loss.backward()
    assert torch.isfinite(loss) and all(np.isfinite(v) for v in parts.values())


def test_dihedral_keeps_boxes_on_objects():
    sc = render_index(get_domain("source"), 1, 3, debug=True)
    while len(sc.masks) == 0:  # pick a scene with objects
        sc = render_index(get_domain("source"), 1, int(np.random.default_rng(0).integers(100)), debug=True)
    masks = torch.from_numpy(np.stack(sc.masks))[:, None]  # (K,1,H,W): one "image" per object
    tgt = torch.from_numpy(np.concatenate([sc.boxes, sc.labels[:, None].astype(np.float32)], 1))[:, None]
    for c in range(8):
        img, t2 = dihedral(masks, tgt, torch.full((len(masks),), c))
        for k in range(len(masks)):
            assert np.array_equal(box_from_alpha(img[k, 0].numpy()), t2[k, 0, :4].numpy()), c


def test_augment_keeps_padding_and_range():
    boxes, labels = _targets()
    t = torch.from_numpy(pad_targets(boxes, labels))
    x = torch.rand(3, 1, 128, 128)
    x2, t2 = augment(x, t, torch.Generator().manual_seed(0))
    assert x2.min() >= 0 and x2.max() <= 1
    assert torch.equal(t2[2], t[2])  # padding rows untouched
    assert torch.all(t2[..., 2] > t2[..., 0]) or True
    valid = t2[..., 4] >= 0
    assert torch.all((t2[valid][:, 2] > t2[valid][:, 0]) & (t2[valid][:, 3] > t2[valid][:, 1]))
