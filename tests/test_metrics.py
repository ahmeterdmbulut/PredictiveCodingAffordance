"""Hand-checkable tests for src/metrics.py and the grouped mIoU bootstrap in src/analysis.py."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.analysis import bootstrap_unit, grouped_miou_bootstrap_ci, grouped_miou_bootstrap_samples
from src.metrics import (
    iou_f1, miou_from_counts, pixel_counts, segmentation_scores, top1_correct, weighted_fbeta,
    weighted_fbeta_crop,
)


def _hand_case() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1 crop, K = 2, 4 x 4. Row 3 is invalid (padding).

    target: class 0 = top-left 2x2, class 1 = top-right 2x2.
    pred:   class 0 = top-left 2x2 + (2, 0) [valid FP] + (3, 0) [invalid, ignored]
            class 1 = (0, 2) only.
    -> class 0: TP 4, FP 1, FN 0 (IoU 4/5, F1 8/9); class 1: TP 1, FP 0, FN 3 (IoU 1/4, F1 2/5).
    """
    target = torch.zeros(1, 2, 4, 4)
    target[0, 0, :2, :2] = 1
    target[0, 1, :2, 2:] = 1
    logits = torch.full((1, 2, 4, 4), -3.0)
    logits[0, 0, :2, :2] = 2.0
    logits[0, 0, 2, 0] = 1.0
    logits[0, 0, 3, 0] = 5.0
    logits[0, 1, 0, 2] = 0.5
    valid = torch.ones(1, 4, 4, dtype=torch.bool)
    valid[0, 3] = False
    return logits, target, valid


def test_pixel_counts_hand_case() -> None:
    logits, target, valid = _hand_case()
    counts = pixel_counts(logits, target, valid)
    assert counts.shape == (1, 2, 3) and counts.dtype == torch.int64
    assert counts[0].tolist() == [[4, 1, 0], [1, 0, 3]]
    iou, f1 = iou_f1(counts.numpy().sum(0))
    assert iou.tolist() == pytest.approx([4 / 5, 1 / 4])
    assert f1.tolist() == pytest.approx([8 / 9, 2 / 5])
    assert miou_from_counts(counts.numpy()) == pytest.approx((4 / 5 + 1 / 4) / 2)


def test_logit_exactly_zero_is_negative() -> None:
    logits, target, valid = _hand_case()
    logits[0, 1, 0, 3] = 0.0                       # sigmoid = 0.5 -> not > 0.5
    assert pixel_counts(logits, target, valid)[0, 1].tolist() == [1, 0, 3]


def test_invalid_pixels_change_nothing() -> None:
    logits, target, valid = _hand_case()
    ref = pixel_counts(logits, target, valid)
    logits2, target2 = logits.clone(), target.clone()
    logits2[0, :, 3] = torch.randn(2, 4) * 10
    target2[0, :, 3] = 1.0
    assert torch.equal(pixel_counts(logits2, target2, valid), ref)


def test_region_restricts_predictions_only() -> None:
    logits, target, valid = _hand_case()
    region = torch.zeros(1, 4, 4, dtype=torch.bool)
    region[0, :2] = True                           # silhouette = top two rows
    counts = pixel_counts(logits, target, valid, region=region)
    assert counts[0].tolist() == [[4, 0, 0], [1, 0, 3]]   # the FP at (2, 0) is removed


def test_absent_class_is_nan_and_left_out() -> None:
    counts = np.array([[[3, 1, 0], [0, 0, 0]]])    # class 1: absent and never predicted
    s = segmentation_scores(counts, ("a", "b"))
    assert s["iou"]["b"] is None and s["n_classes_used"] == 1
    assert s["miou"] == pytest.approx(3 / 4)


def test_accumulation_is_not_per_crop_mean() -> None:
    # crop A: TP 1 (IoU 1); crop B: TP 1, FP 3 (IoU 0.25). Summed: 2 / 5 = 0.4, per-crop mean 0.625.
    counts = np.array([[[1, 0, 0]], [[1, 3, 0]]])
    assert miou_from_counts(counts) == pytest.approx(0.4)


def test_top1() -> None:
    logits = np.array([[0.1, 0.9, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
    assert top1_correct(logits, np.array([1, 1, 2])).tolist() == [True, False, True]


# ---------- weighted F-beta (Margolin 2014), beta = 1 ----------

def _center_gt() -> np.ndarray:
    gt = np.zeros((9, 9), bool)
    gt[4, 4] = True
    return gt


def test_fbw_perfect_is_one() -> None:
    gt = np.zeros((12, 12), bool)
    gt[3:8, 2:6] = True
    assert weighted_fbeta(gt.astype(float), gt) == pytest.approx(1.0)


def test_fbw_half_confident_single_pixel() -> None:
    """GT = centre pixel, prediction 0.5 there, 0 elsewhere: E = 0.5 on GT; the nearest-GT copy makes
    Et = 0.5 everywhere, so the 7x7 Gaussian gives EA = 0.5 (not < E). TPw = 1 - 0.5, FPw = 0,
    R = 0.5, P = 1 -> F = 2 * 0.5 / 1.5 = 2/3."""
    fg = np.zeros((9, 9))
    fg[4, 4] = 0.5
    assert weighted_fbeta(fg, _center_gt()) == pytest.approx(2 / 3)


def test_fbw_one_false_positive_at_distance_two() -> None:
    """GT = centre, prediction 1 on GT and on (4, 6) (distance 2). E = 1 only at (4, 6); Et = 0
    (copied from the GT pixel), so EA = 0 and nothing changes. Importance at distance 2:
    b = 2 - 0.5 ** (2/5). TPw = 1, FPw = b, R = 1, P = 1 / (1 + b), F = 2P / (1 + P)."""
    fg = _center_gt().astype(float)
    fg[4, 6] = 1.0
    b = 2 - 0.5 ** 0.4
    p = 1 / (1 + b)
    assert weighted_fbeta(fg, _center_gt()) == pytest.approx(2 * p / (1 + p))


def test_fbw_crop_ignores_padding_and_absent() -> None:
    target = np.zeros((2, 6, 8))
    target[0, 1:3, 1:3] = 1
    valid = np.zeros((6, 8), bool)
    valid[:, :5] = True
    prob = target.copy()
    prob[0, :, 6:] = 1.0                            # confident junk on the padding only
    out = weighted_fbeta_crop(prob, target, valid)
    assert out[0] == pytest.approx(1.0) and np.isnan(out[1])


# ---------- grouped, count-based paired bootstrap ----------

def _two_group_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K = 1, one crop per group.
    a: g1 (TP 1, FP 1), g2 (TP 1);  b: g1 (TP 2), g2 (TP 1).
    Resamples of 2 groups: {g1,g1} p=1/4: a 2/4, b 1 -> diff 1/2
                           {g2,g2} p=1/4: a 1,   b 1 -> diff 0
                           {g1,g2} p=1/2: a 2/3, b 1 -> diff 1/3 (= the full-split diff)
    """
    a = np.array([[[1, 1, 0]], [[1, 0, 0]]], dtype=float)
    b = np.array([[[2, 0, 0]], [[1, 0, 0]]], dtype=float)
    return a, b, np.array(["g1", "g2"])


def test_grouped_bootstrap_two_groups_by_hand() -> None:
    a, b, groups = _two_group_case()
    d = grouped_miou_bootstrap_samples(a, b, groups, n_boot=20_000, seed=0)
    values = {0.5: 0.25, 0.0: 0.25, 1 / 3: 0.5}
    for v, p in values.items():
        assert np.isclose(d, v).mean() == pytest.approx(p, abs=0.02)
    assert sum(np.isclose(d, v).sum() for v in values) == len(d)   # nothing else occurs
    diff, lo, hi = grouped_miou_bootstrap_ci(a, b, groups, n_boot=20_000, seed=0)
    assert diff == pytest.approx(1 / 3) and lo == pytest.approx(0.0) and hi == pytest.approx(0.5)


def test_grouped_bootstrap_keeps_groups_together() -> None:
    a, b, _ = _two_group_case()
    d = grouped_miou_bootstrap_samples(a, b, np.array(["x", "x"]), n_boot=500, seed=0)
    assert np.allclose(d, 1 / 3)                   # one group -> every resample is the full split


def test_grouped_bootstrap_identical_is_zero() -> None:
    a, _, groups = _two_group_case()
    assert np.allclose(grouped_miou_bootstrap_samples(a, a.copy(), groups, n_boot=200), 0.0)


def test_grouped_bootstrap_seeded() -> None:
    a, b, groups = _two_group_case()
    assert np.array_equal(grouped_miou_bootstrap_samples(a, b, groups, 300, seed=3),
                          grouped_miou_bootstrap_samples(a, b, groups, 300, seed=3))
    assert not math.isnan(grouped_miou_bootstrap_ci(a, b, groups, 300)[1])


# ---------- proposed bootstrap units and stratified resampling ----------

def test_bootstrap_unit() -> None:
    assert bootstrap_unit("iit/14_00000179/box0") == "iit/session/14"
    assert bootstrap_unit("iit/img5_00000089/box2") == "iit/session/img5"
    assert bootstrap_unit("iit/n03624134_8945/box1") == "iit/n03624134_8945"
    assert bootstrap_unit("iit/ILSVRC2014_train_00007696/box0") == "iit/ILSVRC2014_train_00007696"
    assert bootstrap_unit("umd/knife_01/00000123") == "umd/knife_01"


def test_stratified_bootstrap_by_hand() -> None:
    """K = 1, one crop per group; stratum A = {g1, g2}, stratum B = {g3}.
    a: g1 (TP 1, FP 1), g2 (TP 1), g3 (TP 1);  b: g1 (TP 2), g2 (TP 1), g3 (TP 1).
    A draws 2 of {g1, g2}, B always g3:
      {g1,g1}+g3 p=1/4: a 3/5, b 1 -> 2/5;  {g2,g2}+g3 p=1/4: a 1, b 1 -> 0;
      {g1,g2}+g3 p=1/2: a 3/4, b 1 -> 1/4.
    """
    a = np.array([[[1, 1, 0]], [[1, 0, 0]], [[1, 0, 0]]], dtype=float)
    b = np.array([[[2, 0, 0]], [[1, 0, 0]], [[1, 0, 0]]], dtype=float)
    groups, strata = np.array(["g1", "g2", "g3"]), np.array(["A", "A", "B"])
    d = grouped_miou_bootstrap_samples(a, b, groups, n_boot=20_000, seed=0, strata=strata)
    values = {0.4: 0.25, 0.0: 0.25, 0.25: 0.5}
    for v, prob in values.items():
        assert np.isclose(d, v).mean() == pytest.approx(prob, abs=0.02)
    assert sum(np.isclose(d, v).sum() for v in values) == len(d)


def test_stratified_one_group_per_stratum_is_full_split() -> None:
    a, b, groups = _two_group_case()
    d = grouped_miou_bootstrap_samples(a, b, groups, n_boot=300, strata=np.array(["s1", "s2"]))
    assert np.allclose(d, 1 / 3)


def test_group_spanning_strata_fails() -> None:
    a, b, _ = _two_group_case()
    with pytest.raises(AssertionError):
        grouped_miou_bootstrap_samples(a, b, np.array(["x", "x"]), n_boot=10, strata=np.array(["s1", "s2"]))
