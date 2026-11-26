import numpy as np
import pytest

from orbitlite.metrics import average_precision, box_iou, class_ap, evaluate, evaluate_coco_range


def det(boxes, scores, labels):
    return (np.array(boxes, np.float32).reshape(-1, 4), np.array(scores, np.float32),
            np.array(labels, np.int64))


def gt(boxes, labels):
    return (np.array(boxes, np.float32).reshape(-1, 4), np.array(labels, np.int64))


def test_box_iou_values():
    iou = box_iou([[0, 0, 2, 2]], [[1, 1, 3, 3], [0, 0, 2, 2], [5, 5, 6, 6], [0, 0, 1, 2]])
    np.testing.assert_allclose(iou[0], [1 / 7, 1.0, 0.0, 0.5])


def test_perfect_detections():
    g = [gt([[0, 0, 10, 10], [20, 20, 30, 40]], [0, 1])]
    p = [det([[0, 0, 10, 10], [20, 20, 30, 40]], [0.9, 0.8], [0, 1])]
    r = evaluate(p, g, num_classes=2)
    assert r["map"] == pytest.approx(1.0)


def test_high_scoring_false_positive_halves_ap():
    # 1 GT; dets: FP (0.9), TP (0.5) -> precision at recall 1 is 1/2 -> AP = 0.5
    g = [gt([[0, 0, 10, 10]], [0])]
    p = [det([[50, 50, 60, 60], [0, 0, 10, 10]], [0.9, 0.5], [0, 0])]
    assert class_ap(p, g, 0)[0] == pytest.approx(0.5)


def test_hand_computed_interpolation():
    # 2 GT. Ranked: TP, FP, TP -> recall .5,.5,1  precision 1,.5,.667
    # all-point AP = 0.5 * 1 + 0.5 * (2/3)
    g = [gt([[0, 0, 10, 10]], [0]), gt([[0, 0, 10, 10]], [0])]
    p = [det([[0, 0, 10, 10], [40, 40, 50, 50]], [0.9, 0.8], [0, 0]),
         det([[0, 0, 10, 10]], [0.7], [0])]
    assert class_ap(p, g, 0)[0] == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_precision_envelope_uses_later_higher_precision():
    # 3 GT. Ranked: FP, TP, TP, TP -> precision .0,.5,.667,.75 recall 0,1/3,2/3,1
    # envelope at each recall step = .75 -> AP = .75
    g = [gt([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]], [0, 0, 0])]
    p = [det([[90, 90, 99, 99], [0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]],
             [0.9, 0.8, 0.7, 0.6], [0, 0, 0, 0])]
    assert class_ap(p, g, 0)[0] == pytest.approx(0.75)


def test_duplicate_detection_is_false_positive():
    # 2 GT; dets: TP(a) .9, dup(a) .8, TP(b) .7 -> same as TP,FP,TP case
    g = [gt([[0, 0, 10, 10], [20, 20, 30, 30]], [0, 0])]
    p = [det([[0, 0, 10, 10], [0, 0, 10, 11], [20, 20, 30, 30]], [0.9, 0.8, 0.7], [0, 0, 0])]
    assert class_ap(p, g, 0)[0] == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_wrong_class_does_not_match():
    g = [gt([[0, 0, 10, 10]], [0])]
    p = [det([[0, 0, 10, 10]], [0.9], [1])]
    r = evaluate(p, g, num_classes=2)
    assert r["ap"][0] == 0.0
    assert np.isnan(r["ap"][1])  # no GT for class 1 -> excluded from the mean
    assert r["map"] == 0.0


def test_iou_threshold_is_inclusive():
    g = [gt([[0, 0, 10, 10]], [0])]
    p = [det([[0, 0, 10, 5]], [0.9], [0])]  # IoU exactly 0.5
    assert class_ap(p, g, 0, iou_thr=0.5)[0] == pytest.approx(1.0)
    assert class_ap(p, g, 0, iou_thr=0.55)[0] == 0.0


def test_map_is_mean_over_classes_with_gt():
    g = [gt([[0, 0, 10, 10], [20, 20, 30, 30]], [0, 1])]
    p = [det([[0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]], [0.9, 0.8, 0.7], [0, 1, 1])]
    r = evaluate(p, g, num_classes=3)
    assert r["ap"][0] == pytest.approx(1.0)
    assert r["ap"][1] == pytest.approx(0.5)
    assert r["map"] == pytest.approx(0.75)


def test_no_detections_and_empty_images():
    g = [gt(np.zeros((0, 4)), []), gt([[0, 0, 4, 4]], [2])]
    p = [det(np.zeros((0, 4)), [], []), det(np.zeros((0, 4)), [], [])]
    assert evaluate(p, g, 3)["map"] == 0.0


def test_average_precision_monotone_case():
    assert average_precision(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(1.0)
    assert average_precision(np.array([0.5]), np.array([1.0])) == pytest.approx(0.5)


def test_coco_range_below_map50_for_loose_boxes():
    g = [gt([[0, 0, 10, 10]], [0])]
    p = [det([[0, 0, 10, 7]], [0.9], [0])]  # IoU 0.7: TP for thresholds .5-.7 only
    assert evaluate_coco_range(p, g, 1) == pytest.approx(5 / 10)
