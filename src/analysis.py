"""Statistics over saved per-image results: accuracy per timestep, paired bootstrap CIs, best t.

paired_bootstrap_ci averages per-image scores (top-1). mIoU is a ratio of counts summed over
the split, so it has its own bootstrap (grouped_miou_bootstrap_ci) that resamples whole
groups of crops and recomputes mIoU from the sums. Gate 2 groups by image (image_key);
bootstrap_unit is the PROPOSED unit for later analyses (lab session / ImageNet image / UMD tool),
optionally resampled within strata (e.g. imagenet / lab) - not yet a project rule.

All functions take numpy arrays so they can be rerun from the saved .npz files
without the model.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


def accuracy_per_t(correct: np.ndarray) -> np.ndarray:
    """correct: [T+1, N] bool (image n correct at step t) -> accuracy [T+1] in [0, 1]."""
    assert correct.ndim == 2 and correct.shape[1] > 0
    return correct.astype(np.float64).mean(axis=1)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0,
                        level: float = 0.95, chunk: int = 1_000) -> tuple[float, float, float]:
    """Gain mean(b) - mean(a) and its percentile bootstrap CI over images.

    a, b: [N] per-image scores of the SAME images under two conditions (e.g. top-1
    correct at t = 0 and t = 15). Each resample draws N image indices with
    replacement and uses them for both a and b (paired). Returns (gain, lo, hi).
    """
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0
    diff = b.astype(np.float64) - a.astype(np.float64)             # [N]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, chunk):                          # chunks keep idx at ~chunk*N ints
        size = min(chunk, n_boot - start)
        idx = rng.integers(0, len(diff), size=(size, len(diff)))  # [size, N]
        means[start:start + size] = diff[idx].mean(axis=1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return float(diff.mean()), float(lo), float(hi)


def image_key(sample_id: str) -> str:
    """Bootstrap unit of a crop: its source image. 'iit/<stem>/box<i>' -> 'iit/<stem>'; UMD ids
    ('umd/<tool>/<frame>') are already one crop per frame and are returned unchanged."""
    return sample_id.rsplit("/", 1)[0] if sample_id.startswith("iit/") else sample_id


def bootstrap_unit(sample_id: str) -> str:
    """Proposed bootstrap unit (not yet a project rule): crops that are near-copies of each other
    are drawn together.
    'iit/<lab stem>/box<i>'      -> 'iit/session/<session>'  ('14_00000179' -> '14', 'img5_...' -> 'img5')
    'iit/<ImageNet stem>/box<i>' -> 'iit/<stem>'              (one photo)
    'umd/<tool>/<frame>'         -> 'umd/<tool>'              (all frames of one physical tool)
    """
    from src.datasets import iit_group                              # lazy: keeps this module numpy-only

    if sample_id.startswith("iit/"):
        stem = sample_id.split("/")[1]
        return f"iit/session/{stem.split('_')[0]}" if iit_group(stem) == "lab" else f"iit/{stem}"
    if sample_id.startswith("umd/"):
        return sample_id.rsplit("/", 1)[0]
    raise ValueError(f"unknown sample id: {sample_id}")


def _miou_rows(summed: np.ndarray) -> np.ndarray:
    """summed: [R, K, 3] (TP, FP, FN) -> mIoU [R]; classes with TP+FP+FN = 0 are left out."""
    tp, fp, fn = summed[..., 0], summed[..., 1], summed[..., 2]
    denom = tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(denom > 0, tp / denom, np.nan)               # [R, K]
    n = (~np.isnan(iou)).sum(axis=1)
    return np.where(n > 0, np.nansum(iou, axis=1) / np.maximum(n, 1), np.nan)


@dataclass
class GroupIndex:
    gid: np.ndarray                       # [N] group number 0..G-1 of each crop
    G: int
    members: list[np.ndarray] | None      # per stratum: its group numbers (None = no strata)


def group_index(groups: np.ndarray, strata: np.ndarray | None = None) -> GroupIndex:
    """Map per-crop group keys (and optional per-crop strata, constant within a group) to numbers."""
    _, gid = np.unique(np.asarray(groups), return_inverse=True)     # [N] -> 0..G-1
    G = int(gid.max()) + 1
    members = None
    if strata is not None:
        strata = np.asarray(strata)
        g_stratum = np.empty(G, dtype=strata.dtype)
        g_stratum[gid] = strata
        assert np.array_equal(g_stratum[gid], strata), "a group spans several strata"
        members = [np.flatnonzero(g_stratum == s) for s in np.unique(g_stratum)]
    return GroupIndex(gid, G, members)


def group_sums(values: np.ndarray, index: GroupIndex) -> np.ndarray:
    """values [N, ...] per crop -> [G, prod(...)] float64 sums per group."""
    v = np.asarray(values, dtype=np.float64).reshape(len(values), -1)
    s = np.zeros((index.G, v.shape[1]))
    np.add.at(s, index.gid, v)
    return s


def multiplicity_chunks(index: GroupIndex, n_boot: int, seed: int = 0,
                        chunk: int = 500) -> Iterator[np.ndarray]:
    """Bootstrap draws as group multiplicities, chunk by chunk: yields [size, G] (sizes sum to n_boot).

    Each resample draws G groups with replacement; with strata, it draws in every stratum as many
    groups as that stratum has (stratum sizes fixed by design). Every statistic that consumes the
    same (index, n_boot, seed, chunk) sees the SAME resamples, so paired quantities (mIoU, top-1,
    recovery ratios) can be combined per resample."""
    rng = np.random.default_rng(seed)
    G = index.G
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        if index.members is None:
            draw = rng.integers(0, G, size=(size, G))                # [size, G]
        else:                                                        # [size, G], G_s draws per stratum
            draw = np.concatenate([m[rng.integers(0, len(m), size=(size, len(m)))] for m in index.members], axis=1)
        mult = np.zeros((size, G))
        np.add.at(mult, (np.repeat(np.arange(size), G), draw.ravel()), 1.0)
        yield mult


def grouped_miou_bootstrap_samples(counts_a: np.ndarray, counts_b: np.ndarray, groups: np.ndarray,
                                   n_boot: int = 10_000, seed: int = 0, chunk: int = 500,
                                   strata: np.ndarray | None = None) -> np.ndarray:
    """Bootstrap distribution of mIoU(b) - mIoU(a) with whole groups resampled -> [n_boot].

    counts_a, counts_b: [N, K, 3] per-crop TP/FP/FN (float allowed, e.g. a seed mean) of the
    SAME crops under two predictors (paired). groups: [N] group key per crop (IIT-AFF image
    stem), so all crops of one image are drawn together. Each resample draws G groups with
    replacement, sums the counts of the drawn crops (with multiplicity) and recomputes mIoU
    from the sums, exactly as for the full split.
    strata: optional [N] stratum per crop (constant within a group); see multiplicity_chunks.
    """
    assert counts_a.shape == counts_b.shape and counts_a.ndim == 3 and counts_a.shape[-1] == 3
    index = group_index(groups, strata)
    sums = [group_sums(c, index) for c in (counts_a, counts_b)]      # [G, K*3] each
    out, start = np.empty(n_boot), 0
    for mult in multiplicity_chunks(index, n_boot, seed, chunk):
        size = len(mult)
        a = _miou_rows((mult @ sums[0]).reshape(size, -1, 3))
        b = _miou_rows((mult @ sums[1]).reshape(size, -1, 3))
        out[start:start + size] = b - a
        start += size
    return out


def grouped_top1_bootstrap_samples(correct_a: np.ndarray, correct_b: np.ndarray, groups: np.ndarray,
                                   n_boot: int = 10_000, seed: int = 0, chunk: int = 500,
                                   strata: np.ndarray | None = None) -> np.ndarray:
    """Bootstrap distribution of top-1(b) - top-1(a) with whole groups resampled -> [n_boot].

    correct_a, correct_b: [N] per-crop correctness of the SAME crops (bool, or float such as the
    mean over decoder seeds). Each resample's top-1 = sum of drawn crops' correctness / number of
    drawn crops (crop-weighted, as for the full split). Same draws as grouped_miou_bootstrap_samples
    for equal (groups, strata, n_boot, seed, chunk)."""
    assert correct_a.shape == correct_b.shape and correct_a.ndim == 1
    index = group_index(groups, strata)
    s = group_sums(np.stack([correct_a, correct_b, np.ones(len(correct_a))], axis=1), index)  # [G, 3]
    out, start = np.empty(n_boot), 0
    for mult in multiplicity_chunks(index, n_boot, seed, chunk):
        tot = mult @ s                                                 # [size, 3]
        out[start:start + len(mult)] = (tot[:, 1] - tot[:, 0]) / tot[:, 2]
        start += len(mult)
    return out


def grouped_top1_bootstrap_ci(correct_a: np.ndarray, correct_b: np.ndarray, groups: np.ndarray,
                              n_boot: int = 10_000, seed: int = 0, level: float = 0.95,
                              strata: np.ndarray | None = None) -> tuple[float, float, float]:
    """(top-1(b) - top-1(a) on the full split, percentile CI lo, hi) with whole-group resampling."""
    full = float(np.mean(np.asarray(correct_b, np.float64)) - np.mean(np.asarray(correct_a, np.float64)))
    diffs = grouped_top1_bootstrap_samples(correct_a, correct_b, groups, n_boot, seed, strata=strata)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(diffs, [alpha, 1 - alpha])
    return full, float(lo), float(hi)


def grouped_miou_bootstrap_ci(counts_a: np.ndarray, counts_b: np.ndarray, groups: np.ndarray,
                              n_boot: int = 10_000, seed: int = 0, level: float = 0.95,
                              strata: np.ndarray | None = None) -> tuple[float, float, float]:
    """(mIoU(b) - mIoU(a) on the full split, percentile CI lo, hi) with whole-group resampling."""
    full = _miou_rows(np.stack([np.asarray(counts_a, np.float64).sum(0),
                                np.asarray(counts_b, np.float64).sum(0)]))
    diffs = grouped_miou_bootstrap_samples(counts_a, counts_b, groups, n_boot, seed, strata=strata)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(diffs, [alpha, 1 - alpha])
    return float(full[1] - full[0]), float(lo), float(hi)


def best_t(acc: np.ndarray, t_min: int = 1) -> int:
    """argmax over t >= t_min of acc [T+1]; ties go to the earliest t.

    Chosen on the same images it is reported on, so its gain is optimistic.
    """
    assert len(acc) > t_min
    return t_min + int(np.argmax(acc[t_min:]))


def recovery_ratio(m_deg_t0: np.ndarray | float, m_deg_T: np.ndarray | float,
                   m_clean_t0: np.ndarray | float) -> np.ndarray:
    """R = [m(T) - m(0)] / [m(0, clean) - m(0, degraded)] (elementwise); NaN where the denominator <= 0."""
    num = np.asarray(m_deg_T, np.float64) - np.asarray(m_deg_t0, np.float64)
    den = np.asarray(m_clean_t0, np.float64) - np.asarray(m_deg_t0, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def ci_with_undefined(samples: np.ndarray, level: float = 0.95, max_undefined_share: float = 0.05) -> dict:
    """Percentile CI over the defined (non-NaN) bootstrap samples; reports how many were undefined.

    CLAUDE.md: resamples with a denominator <= 0 (NaN here) are excluded and counted; if more than
    max_undefined_share of them are undefined, no CI is reported (lo = hi = None)."""
    samples = np.asarray(samples, np.float64)
    undefined = int(np.isnan(samples).sum())
    share = undefined / len(samples)
    out = {"n_boot": int(len(samples)), "n_undefined": undefined, "undefined_share": share, "lo": None, "hi": None}
    if share <= max_undefined_share:
        alpha = (1 - level) / 2
        lo, hi = np.quantile(samples[~np.isnan(samples)], [alpha, 1 - alpha])
        out["lo"], out["hi"] = float(lo), float(hi)
    return out


def median_part_share(gt_pixels: np.ndarray, valid_pixels: np.ndarray) -> np.ndarray:
    """Per affordance: median over crops that contain it of gt pixels / valid pixels -> [K] (NaN if absent).
    Same definition as scripts/analyze_degradations.py L118-121 (computed on val)."""
    share = gt_pixels / np.maximum(valid_pixels, 1)[:, None]          # [N, K]
    present = gt_pixels > 0
    return np.array([np.median(share[present[:, k], k]) if present[:, k].any() else np.nan
                     for k in range(gt_pixels.shape[1])])


def part_size_split(counts: np.ndarray, gt_pixels: np.ndarray, valid_pixels: np.ndarray,
                    thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split per-crop counts [..., N, K, 3] into small parts, large parts and FP of absent classes.

    A part = (crop, affordance) with gt pixels > 0; small if share < thresholds[k] (val median).
    TP, FN and FP of a present class go to that part's group. FP of a class absent from the crop
    go to `absent_fp` only (no IoU). Returns small [..., N, K, 3], large [..., N, K, 3],
    absent_fp [..., N, K]; small + large + absent FP add up to counts."""
    share = gt_pixels / np.maximum(valid_pixels, 1)[:, None]           # [N, K]
    present = gt_pixels > 0
    small = present & (share < np.asarray(thresholds)[None, :])        # [N, K]
    large = present & ~small
    c = np.asarray(counts)
    return c * small[..., None], c * large[..., None], c[..., 1] * ~present


LABELS = ("PC lowers mIoU", "no gain", "gain, ratio comparison not possible", "affordance-specific",
          "generic robustness", "affordance gains less than category", "gain, no category")


def outcome_label(gain_lo: float, gain_hi: float, has_category: bool, denominators_ok: bool,
                  rdiff_lo: float | None, rdiff_hi: float | None) -> str:
    """CLAUDE.md outcome label of one degraded condition (main model, whole test split).

    gain_lo/hi: 95 % CI of mIoU(10) - mIoU(0). denominators_ok: both R denominators >= 2 pp on the
    full split. rdiff_lo/hi: CI of R_aff - R_cat (None if not reported, e.g. > 5 % undefined)."""
    if gain_hi < 0:
        return LABELS[0]
    if gain_lo <= 0:
        return LABELS[1]
    if not has_category:
        return LABELS[6]
    if not denominators_ok or rdiff_lo is None or rdiff_hi is None:
        return LABELS[2]
    if rdiff_lo > 0:
        return LABELS[3]
    if rdiff_hi < 0:
        return LABELS[5]
    return LABELS[4]
