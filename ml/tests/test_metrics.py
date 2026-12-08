import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import (  # noqa: E402
    Box,
    ImageRecord,
    average_precision,
    evaluate_class,
    gt_recall_by_bucket,
    iou_matrix,
    match_image,
    operating_point,
    relabel,
)


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]])


def test_match_prefers_high_score_and_each_gt_once():
    gt = [Box((0, 0, 10, 10), "cow")]
    pred = [Box((0, 0, 10, 10), "cow", 0.6), Box((1, 0, 11, 10), "cow", 0.9)]
    tp, _, used = match_image(gt, pred, 0.5)
    assert tp.tolist() == [False, True]  # the 0.9 box takes the GT, the duplicate is FP
    assert used.tolist() == [True]


def test_ap_perfect_and_empty():
    assert average_precision(np.array([0.9, 0.8]), np.array([True, True]), 2) == pytest.approx(1.0)
    assert average_precision(np.array([]), np.array([], dtype=bool), 3) == 0.0
    assert math.isnan(average_precision(np.array([0.5]), np.array([False]), 0))


def test_ap_half_recall():
    # one of two GT found, no FP: precision 1 up to recall 0.5, then 0 -> AP ≈ 51/101
    ap = average_precision(np.array([0.9]), np.array([True]), 2)
    assert ap == pytest.approx(51 / 101)


def test_ap_fp_ranked_above_tp():
    # FP at 0.9, TP at 0.8, 1 GT: precision at recall 1 is 0.5
    ap = average_precision(np.array([0.9, 0.8]), np.array([False, True]), 1)
    assert ap == pytest.approx(0.5)


def _records():
    r1 = ImageRecord("a.jpg", 100, 100, gt=[Box((0, 0, 10, 10), "cow"), Box((50, 50, 60, 70), "dog")])
    r1.pred = [Box((0, 0, 10, 10), "cow", 0.9), Box((80, 80, 90, 90), "cow", 0.3), Box((50, 50, 60, 70), "goat", 0.7)]
    r2 = ImageRecord("b.jpg", 100, 100, gt=[Box((20, 20, 40, 40), "cow")])
    r2.pred = []
    return [r1, r2]


def test_operating_point_counts():
    op = operating_point(_records(), "cow", conf=0.25)
    assert (op["tp"], op["fp"], op["fn"]) == (1, 1, 1)
    assert op["recall"] == pytest.approx(0.5)
    op_hi = operating_point(_records(), "cow", conf=0.5)
    assert (op_hi["tp"], op_hi["fp"], op_hi["fn"]) == (1, 0, 1)


def test_class_agnostic_counts_wrong_species_as_found():
    recs = _records()
    assert operating_point(recs, "dog", 0.25)["recall"] == 0.0  # dog was called "goat"
    agn = relabel(recs, {"cow": "animal", "dog": "animal", "goat": "animal"})
    op = operating_point(agn, "animal", 0.25)
    assert op["tp"] == 2 and op["fn"] == 1


def test_wilson_interval():
    from eval.metrics import wilson_interval

    lo, hi = wilson_interval(3, 4)
    assert 0.25 < lo < 0.35 and 0.9 < hi < 0.97
    lo, hi = wilson_interval(500, 1000)
    assert hi - lo < 0.07
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


def test_evaluate_class_and_buckets():
    m = evaluate_class(_records(), "cow")
    assert m["n_gt"] == 2
    assert 0 < m["ap50"] < 1
    stats = gt_recall_by_bucket(_records(), {"cow"}, 0.25, lambda r, b: "small" if b.xyxy[3] - b.xyxy[1] < 15 else "large")
    assert stats["small"] == {"n": 1, "found": 1, "recall": 1.0}
    assert stats["large"] == {"n": 1, "found": 0, "recall": 0.0}
