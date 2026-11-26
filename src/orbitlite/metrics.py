"""Detection metrics: per-class average precision and mAP.

Matching follows PASCAL VOC: detections of a class are processed in order of
decreasing score; each is matched to the ground-truth box (same image, same
class) with the highest IoU. If that IoU >= threshold and the GT box is not yet
taken, it is a true positive, otherwise a false positive. AP is the area under
the precision envelope using all-point interpolation (VOC 2010+).

Classes without any ground truth are excluded from the mean.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Detections = tuple[np.ndarray, np.ndarray, np.ndarray]  # boxes (N,4), scores (N,), labels (N,)
GroundTruth = tuple[np.ndarray, np.ndarray]  # boxes (M,4), labels (M,)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) xyxy boxes."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated AP from recall/precision arrays ordered by score."""
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def class_ap(
    preds: Sequence[Detections], gts: Sequence[GroundTruth], cls: int, iou_thr: float = 0.5
) -> tuple[float, int]:
    """AP for one class. Returns (ap, num_gt); ap is nan when num_gt == 0."""
    gt_boxes = [g[0][g[1] == cls] for g in gts]
    n_gt = int(sum(len(b) for b in gt_boxes))
    det_img, det_score, det_box = [], [], []
    for i, (boxes, scores, labels) in enumerate(preds):
        sel = labels == cls
        det_img.append(np.full(int(sel.sum()), i))
        det_score.append(scores[sel])
        det_box.append(boxes[sel].reshape(-1, 4))
    if n_gt == 0:
        return float("nan"), 0
    if not det_img or sum(len(d) for d in det_img) == 0:
        return 0.0, n_gt
    img = np.concatenate(det_img)
    score = np.concatenate(det_score)
    box = np.concatenate(det_box)
    order = np.argsort(-score, kind="stable")
    img, box = img[order], box[order]
    # IoU of every detection against the GT of its own image
    best_iou = np.zeros(len(img))
    best_gt = np.full(len(img), -1)
    for i in np.unique(img):
        sel = np.nonzero(img == i)[0]
        if len(gt_boxes[i]) == 0:
            continue
        ious = box_iou(box[sel], gt_boxes[i])
        best_gt[sel] = ious.argmax(1)
        best_iou[sel] = ious.max(1)
    taken = [np.zeros(len(b), bool) for b in gt_boxes]
    tp = np.zeros(len(img))
    for d in range(len(img)):
        g = best_gt[d]
        if g >= 0 and best_iou[d] >= iou_thr and not taken[img[d]][g]:
            taken[img[d]][g] = True
            tp[d] = 1
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, np.finfo(np.float64).eps)
    return average_precision(recall, precision), n_gt


def evaluate(
    preds: Sequence[Detections],
    gts: Sequence[GroundTruth],
    num_classes: int,
    iou_thr: float = 0.5,
) -> dict:
    """Returns {"map": float, "ap": [per-class AP or nan], "n_gt": [...]}."""
    aps, ngts = [], []
    for c in range(num_classes):
        ap, n = class_ap(preds, gts, c, iou_thr)
        aps.append(ap)
        ngts.append(n)
    valid = [a for a in aps if not np.isnan(a)]
    return {"map": float(np.mean(valid)) if valid else float("nan"), "ap": aps, "n_gt": ngts,
            "iou_thr": iou_thr}


def evaluate_coco_range(
    preds: Sequence[Detections], gts: Sequence[GroundTruth], num_classes: int
) -> float:
    """Mean of mAP over IoU thresholds 0.50:0.05:0.95 (VOC-style AP at each)."""
    vals = [evaluate(preds, gts, num_classes, t)["map"] for t in np.linspace(0.5, 0.95, 10).round(2)]
    return float(np.mean(vals))
