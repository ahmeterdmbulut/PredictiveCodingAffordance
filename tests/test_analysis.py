"""Hand-checkable tests for src/analysis.py. Run with: python -m pytest tests/test_analysis.py -v"""
import numpy as np
import pytest

from src.analysis import accuracy_per_t, best_t, paired_bootstrap_ci


def test_accuracy_per_t() -> None:
    correct = np.array([[1, 0, 0, 0],      # t = 0: 1/4
                        [1, 1, 1, 0]],     # t = 1: 3/4
                       dtype=bool)
    assert accuracy_per_t(correct).tolist() == [0.25, 0.75]


def test_gain_is_difference_of_accuracies() -> None:
    a = np.array([1, 0, 0, 0], dtype=bool)  # 1/4
    b = np.array([1, 1, 1, 0], dtype=bool)  # 3/4
    gain, lo, hi = paired_bootstrap_ci(a, b, n_boot=2_000)
    assert gain == 0.5
    assert 0.0 <= lo <= gain <= hi <= 1.0   # per-image diffs are 0 or 1


def test_constant_difference_collapses_ci() -> None:
    a = np.zeros(10)
    b = np.full(10, 0.3)                     # every image gains exactly 0.3
    gain, lo, hi = paired_bootstrap_ci(a, b, n_boot=500)
    assert gain == pytest.approx(0.3) and lo == pytest.approx(0.3) and hi == pytest.approx(0.3)


def test_pairing_removes_shared_image_variance() -> None:
    # Image difficulty varies a lot but b = a + 0.1 for every image:
    # a paired CI is a point; an unpaired one would be wide.
    a = np.linspace(0, 1, 50)
    gain, lo, hi = paired_bootstrap_ci(a, a + 0.1, n_boot=500)
    assert hi - lo == pytest.approx(0.0, abs=1e-12)


def test_bootstrap_reproducible_and_chunk_independent() -> None:
    # Continuous scores: with 0/1 scores every resample mean is a multiple of 1/N,
    # so two seeds can give identical percentile CIs.
    rng = np.random.default_rng(1)
    a, b = rng.random(30), rng.random(30)
    first = paired_bootstrap_ci(a, b, n_boot=1_000, seed=3)
    assert first == paired_bootstrap_ci(a, b, n_boot=1_000, seed=3)
    assert first != paired_bootstrap_ci(a, b, n_boot=1_000, seed=4)
    # 1,000 rows in chunks of 1,000 or 250 draw the same random numbers in the same order
    assert first == paired_bootstrap_ci(a, b, n_boot=1_000, seed=3, chunk=250)


def test_best_t_skips_t0_and_takes_first_tie() -> None:
    acc = np.array([0.9, 0.5, 0.7, 0.7, 0.6])
    assert best_t(acc) == 2          # t = 0 (0.9) excluded; tie at 2 and 3 -> 2
    assert best_t(acc, t_min=0) == 0


# --- main experiment analysis (CLAUDE.md "Main experiment decisions") ---
from src.analysis import (LABELS, ci_with_undefined, group_index, grouped_miou_bootstrap_samples,  # noqa: E402
                          grouped_top1_bootstrap_ci, grouped_top1_bootstrap_samples, median_part_share,
                          multiplicity_chunks, outcome_label, part_size_split, recovery_ratio)


def test_grouped_top1_two_groups_exact_distribution() -> None:
    # Group g1 = 2 crops (a: 1, 0; b: 1, 1), group g2 = 1 crop (a: 0; b: 0). Two groups drawn:
    # {g1, g1} p 1/4 -> 4/4 - 2/4 = 1/2; {g2, g2} p 1/4 -> 0; {g1, g2} p 1/2 -> 2/3 - 1/3 = 1/3.
    a, b = np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0])
    groups = np.array(["g1", "g1", "g2"])
    d = grouped_top1_bootstrap_samples(a, b, groups, n_boot=20_000, seed=0)
    for value, p in ((0.5, 0.25), (0.0, 0.25), (1 / 3, 0.5)):
        assert abs(np.isclose(d, value).mean() - p) < 0.02
    assert np.isclose(d, 0.5).sum() + np.isclose(d, 0.0).sum() + np.isclose(d, 1 / 3).sum() == len(d)
    full, lo, hi = grouped_top1_bootstrap_ci(a, b, groups, n_boot=20_000, seed=0)
    assert np.isclose(full, 1 / 3) and lo == 0.0 and hi == 0.5


def test_top1_and_miou_bootstraps_use_the_same_draws() -> None:
    # With one crop per group and one class whose TP = correct, FP = 1 - correct, FN = 0,
    # IoU = sum(TP) / N = top-1, so both bootstraps must give identical samples.
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 40).astype(float), rng.integers(0, 2, 40).astype(float)
    groups, strata = np.arange(40), np.arange(40) % 2
    to_counts = lambda c: np.stack([c, 1 - c, np.zeros_like(c)], axis=1)[:, None, :]   # [N, 1, 3]
    m = grouped_miou_bootstrap_samples(to_counts(a), to_counts(b), groups, n_boot=300, seed=4, strata=strata)
    t = grouped_top1_bootstrap_samples(a, b, groups, n_boot=300, seed=4, strata=strata)
    assert np.allclose(m, t)


def test_multiplicities_keep_stratum_sizes() -> None:
    groups = np.array([0, 0, 1, 2, 3, 3, 4])
    strata = np.array(["x", "x", "x", "y", "y", "y", "y"])         # x: groups 0, 1; y: groups 2, 3, 4
    index = group_index(groups, strata)
    for mult in multiplicity_chunks(index, n_boot=50, seed=1, chunk=20):
        assert np.all(mult[:, :2].sum(1) == 2) and np.all(mult[:, 2:].sum(1) == 3)


def test_recovery_ratio_hand_values() -> None:
    # clean 0.8, degraded t = 0 0.4, t = 10 0.5 -> 0.1 / 0.4 = 0.25; denominator 0 or < 0 -> NaN.
    r = recovery_ratio(np.array([0.4, 0.8, 0.9]), np.array([0.5, 0.9, 0.95]), np.array([0.8, 0.8, 0.8]))
    assert np.isclose(r[0], 0.25) and np.isnan(r[1]) and np.isnan(r[2])
    assert np.isclose(recovery_ratio(0.5, 0.4, 0.7), -0.5)          # PC makes it worse


def test_ci_with_undefined_drops_nan_and_applies_5_percent_rule() -> None:
    s = np.concatenate([np.linspace(0, 1, 96), [np.nan] * 4])        # 4 % undefined -> CI over the 96
    out = ci_with_undefined(s)
    assert out["n_undefined"] == 4 and np.isclose(out["undefined_share"], 0.04)
    assert np.isclose(out["lo"], np.quantile(np.linspace(0, 1, 96), 0.025))
    out = ci_with_undefined(np.concatenate([np.linspace(0, 1, 94), [np.nan] * 6]))   # 6 % -> no CI
    assert out["lo"] is None and out["hi"] is None and out["n_undefined"] == 6


def test_part_size_split_hand_case() -> None:
    # 2 crops, 2 classes, 100 valid px each. Thresholds (val medians) 0.2 and 0.2.
    # crop 0: class 0 has 10 gt px (share 0.1 -> small), class 1 has 50 (0.5 -> large).
    # crop 1: class 0 has 30 gt px (0.3 -> large), class 1 absent (its FP 7 -> absent bucket).
    gt = np.array([[10, 50], [30, 0]])
    valid = np.array([100, 100])
    counts = np.array([[[8, 3, 2], [40, 5, 10]], [[20, 4, 10], [0, 7, 0]]])       # [N, K, 3]
    small, large, absent = part_size_split(counts, gt, valid, np.array([0.2, 0.2]))
    assert small.sum(0).tolist() == [[8, 3, 2], [0, 0, 0]]
    assert large.sum(0).tolist() == [[20, 4, 10], [40, 5, 10]]
    assert absent.tolist() == [[0, 0], [0, 7]]
    assert np.array_equal(small + large + np.stack([np.zeros_like(absent), absent, np.zeros_like(absent)], -1), counts)
    assert np.allclose(median_part_share(gt, valid), [0.2, 0.5])     # class 0: median(0.1, 0.3)


def test_outcome_label_every_branch() -> None:
    assert outcome_label(-0.03, -0.01, True, True, 0.1, 0.2) == LABELS[0]           # PC lowers mIoU
    assert outcome_label(-0.01, 0.02, True, True, 0.1, 0.2) == LABELS[1]            # no gain
    assert outcome_label(0.01, 0.02, True, False, 0.1, 0.2) == LABELS[2]            # denominator < 2 pp
    assert outcome_label(0.01, 0.02, True, True, None, None) == LABELS[2]           # R CI not reported
    assert outcome_label(0.01, 0.02, True, True, 0.05, 0.3) == LABELS[3]            # affordance-specific
    assert outcome_label(0.01, 0.02, True, True, -0.1, 0.3) == LABELS[4]            # generic robustness
    assert outcome_label(0.01, 0.02, True, True, -0.3, -0.1) == LABELS[5]           # aff. gains less
    assert outcome_label(0.01, 0.02, False, False, None, None) == LABELS[6]         # UMD novel
