import numpy as np
import pytest

from orbitlite import NUM_CLASSES
from orbitlite.data import generate, load, save
from orbitlite.synth import BOX_ALPHA_THRESHOLD, box_from_alpha, get_domain, render_index


@pytest.mark.parametrize("domain", ["source", "target"])
def test_deterministic(domain):
    cfg = get_domain(domain)
    a, b = render_index(cfg, 3, 11), render_index(cfg, 3, 11)
    assert np.array_equal(a.image, b.image)
    assert np.array_equal(a.boxes, b.boxes)
    assert not np.array_equal(a.image, render_index(cfg, 3, 12).image)


@pytest.mark.parametrize("domain", ["source", "target"])
def test_boxes_match_rendered_objects(domain):
    cfg = get_domain(domain)
    n_checked = 0
    for i in range(60):
        sc = render_index(cfg, 5, i, debug=True)
        size = cfg.image_size
        assert sc.image.shape == (size, size) and sc.image.dtype == np.uint8
        assert len(sc.boxes) == len(sc.labels) == len(sc.masks)
        covered = np.zeros((size, size), bool)
        for box, label, mask, alpha in zip(sc.boxes, sc.labels, sc.masks, sc.alphas):
            assert 0 <= label < NUM_CLASSES
            # the label box is exactly the tight box of the object's coverage mask
            assert np.array_equal(box, box_from_alpha(mask))
            assert 0 <= box[0] < box[2] <= size and 0 <= box[1] < box[3] <= size
            x1, y1, x2, y2 = box.astype(int)
            inside = np.zeros_like(mask, bool)
            inside[y1:y2, x1:x2] = True
            # no significant coverage outside the box
            assert mask[~inside].max(initial=0) < BOX_ALPHA_THRESHOLD
            # every box edge row/column contains object pixels (tightness)
            m = mask >= BOX_ALPHA_THRESHOLD
            assert m[y1:y2, x1].any() and m[y1:y2, x2 - 1].any()
            assert m[y1, x1:x2].any() and m[y2 - 1, x1:x2].any()
            # the object actually changed the image inside its box
            diff = np.abs(sc.radiance - sc.background)[m]
            assert diff.mean() > 0.02
            assert np.all(mask <= alpha)  # visible part is a subset of the object
            covered |= alpha > 0
            n_checked += 1
        # outside all objects the pre-sensor image is exactly the background
        assert np.array_equal(sc.radiance[~covered], sc.background[~covered])
    assert n_checked > 30


def test_box_from_alpha_convention():
    a = np.zeros((10, 10), np.float32)
    a[2:5, 3:6] = 1.0  # rows 2..4, cols 3..5
    a[7, 7] = 0.1  # below threshold: ignored
    assert box_from_alpha(a).tolist() == [3, 2, 6, 5]
    assert box_from_alpha(np.zeros((4, 4))) is None


def test_domains_differ():
    s = generate("source", 64, seed=1, workers=1).images.astype(np.float32)
    t = generate("target", 64, seed=1, workers=1).images.astype(np.float32)
    # the target sensor has a black level, stronger noise and different optics
    assert abs(s.mean() - t.mean()) > 2 or abs(s.std() - t.std()) > 2


def test_dataset_roundtrip(tmp_path):
    ds = generate("source", 24, seed=9, workers=2)
    assert any(len(b) == 0 for b in ds.boxes) or True  # empty images are allowed
    save(ds, tmp_path / "d.npz")
    ds2 = load(tmp_path / "d.npz")
    assert np.array_equal(ds.images, ds2.images)
    assert len(ds2.boxes) == len(ds.boxes)
    for a, b, la, lb in zip(ds.boxes, ds2.boxes, ds.labels, ds2.labels):
        assert np.array_equal(a, b) and np.array_equal(la, lb)
    assert ds2.meta["domain"]["name"] == "source"


def test_worker_count_does_not_change_content():
    a = generate("target", 10, seed=4, workers=1)
    b = generate("target", 10, seed=4, workers=3)
    assert np.array_equal(a.images, b.images)
