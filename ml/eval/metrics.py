"""Detection metrics, written out explicitly so every number is explainable.

Concepts (plain words):
- A prediction is a **true positive (TP)** if it overlaps a not-yet-matched
  ground-truth (GT) box of the same class with IoU >= threshold; otherwise it is
  a **false positive (FP)**. GT boxes never matched are **false negatives (FN)**
  = missed objects.
- **Precision** = TP / (TP + FP): of the boxes we drew, how many were real.
- **Recall** = TP / (TP + FN): of the real objects, how many we found. For a
  safety system recall on animals matters most.
- **AP (average precision)** summarises the whole precision-recall curve for one
  class, over all confidence thresholds (COCO 101-point method).
- **mAP50** = mean AP over classes at IoU 0.5; **mAP50-95** = mean over IoU
  0.50, 0.55, ..., 0.95 (also rewards tight boxes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


@dataclass
class Box:
    xyxy: tuple[float, float, float, float]
    cls: str
    score: float = 1.0  # GT boxes: 1.0


@dataclass
class ImageRecord:
    image_id: str
    width: int
    height: int
    gt: list[Box] = field(default_factory=list)
    pred: list[Box] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and b (M,4), xyxy. Returns (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_image(gt: list[Box], pred: list[Box], iou_thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy matching within one image and one class (caller filters by class).

    Predictions are processed from highest to lowest score; each takes the
    unmatched GT with the highest IoU if that IoU >= iou_thr.
    Returns (pred_is_tp[bool, in input order], pred_best_iou, gt_matched[bool]).
    """
    order = np.argsort([-p.score for p in pred], kind="stable")
    g = np.array([b.xyxy for b in gt], dtype=float).reshape(-1, 4)
    p = np.array([b.xyxy for b in pred], dtype=float).reshape(-1, 4)
    ious = iou_matrix(p, g)
    gt_used = np.zeros(len(gt), dtype=bool)
    tp = np.zeros(len(pred), dtype=bool)
    best = np.zeros(len(pred))
    for i in order:
        if len(gt) == 0:
            break
        cand = np.where(gt_used, -1.0, ious[i])
        j = int(np.argmax(cand))
        best[i] = ious[i].max()
        if cand[j] >= iou_thr:
            tp[i] = True
            gt_used[j] = True
    return tp, best, gt_used


def average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """COCO-style 101-point interpolated AP. NaN if the class has no GT."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(float)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1.0 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    # Precision envelope: best precision achievable at this recall or higher.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    interp = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(interp.mean())


def evaluate_class(records: list[ImageRecord], cls: str) -> dict:
    """AP at every IoU threshold for one class."""
    n_gt = sum(1 for r in records for b in r.gt if b.cls == cls)
    aps = {}
    for thr in IOU_THRESHOLDS:
        scores, tps = [], []
        for r in records:
            g = [b for b in r.gt if b.cls == cls]
            p = [b for b in r.pred if b.cls == cls]
            if not p:
                continue
            tp, _, _ = match_image(g, p, float(thr))
            scores.extend(b.score for b in p)
            tps.extend(tp.tolist())
        aps[float(thr)] = average_precision(np.array(scores), np.array(tps, dtype=bool), n_gt)
    ap50 = aps[0.5]
    ap50_95 = float(np.mean(list(aps.values()))) if n_gt else float("nan")
    return {"n_gt": n_gt, "ap50": ap50, "ap50_95": ap50_95}


def operating_point(records: list[ImageRecord], cls: str, conf: float, iou_thr: float = 0.5) -> dict:
    """Precision / recall when we only keep predictions with score >= conf (what the app shows)."""
    tp = fp = fn = 0
    for r in records:
        g = [b for b in r.gt if b.cls == cls]
        p = [b for b in r.pred if b.cls == cls and b.score >= conf]
        t, _, used = match_image(g, p, iou_thr)
        tp += int(t.sum())
        fp += int((~t).sum())
        fn += int((~used).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
    }


def gt_recall_by_bucket(
    records: list[ImageRecord], classes: set[str], conf: float, bucket_of, iou_thr: float = 0.5
) -> dict[str, dict]:
    """Recall split by a per-GT bucket function `bucket_of(record, gt_box) -> str` (e.g. size / distance proxy)."""
    stats: dict[str, dict] = {}
    for r in records:
        for cls in {b.cls for b in r.gt if b.cls in classes}:
            g = [b for b in r.gt if b.cls == cls]
            p = [b for b in r.pred if b.cls == cls and b.score >= conf]
            _, _, used = match_image(g, p, iou_thr)
            for box, hit in zip(g, used):
                s = stats.setdefault(bucket_of(r, box), {"n": 0, "found": 0})
                s["n"] += 1
                s["found"] += int(hit)
    for s in stats.values():
        s["recall"] = s["found"] / s["n"] if s["n"] else float("nan")
    return stats


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion k/n (Wilson score). With few
    examples the interval is wide: e.g. 3 of 4 found -> roughly 30%..95%."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def relabel(records: list[ImageRecord], mapping: dict[str, str]) -> list[ImageRecord]:
    """Copy records with classes renamed (e.g. every animal -> 'animal' for class-agnostic metrics)."""
    out = []
    for r in records:
        out.append(
            ImageRecord(
                r.image_id,
                r.width,
                r.height,
                [Box(b.xyxy, mapping.get(b.cls, b.cls), b.score) for b in r.gt],
                [Box(b.xyxy, mapping.get(b.cls, b.cls), b.score) for b in r.pred],
                set(r.tags),
            )
        )
    return out
