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


def grouped_miou_bootstrap_samples(counts_a: np.ndarray, counts_b: np.ndarray, groups: np.ndarray,
                                   n_boot: int = 10_000, seed: int = 0, chunk: int = 500,
                                   strata: np.ndarray | None = None) -> np.ndarray:
    """Bootstrap distribution of mIoU(b) - mIoU(a) with whole groups resampled -> [n_boot].

    counts_a, counts_b: [N, K, 3] per-crop TP/FP/FN (float allowed, e.g. a seed mean) of the
    SAME crops under two predictors (paired). groups: [N] group key per crop (IIT-AFF image
    stem), so all crops of one image are drawn together. Each resample draws G groups with
    replacement, sums the counts of the drawn crops (with multiplicity) and recomputes mIoU
    from the sums, exactly as for the full split.
    strata: optional [N] stratum per crop (constant within a group). Then each resample draws, in
    every stratum separately, as many groups as that stratum has (stratum sizes fixed by design).
    """
    assert counts_a.shape == counts_b.shape and counts_a.ndim == 3 and counts_a.shape[-1] == 3
    _, gid = np.unique(np.asarray(groups), return_inverse=True)     # [N] -> 0..G-1
    G = int(gid.max()) + 1
    members = None                                                   # per stratum: its group ids
    if strata is not None:
        strata = np.asarray(strata)
        g_stratum = np.empty(G, dtype=strata.dtype)
        g_stratum[gid] = strata
        assert np.array_equal(g_stratum[gid], strata), "a group spans several strata"
        members = [np.flatnonzero(g_stratum == s) for s in np.unique(g_stratum)]
    K3 = counts_a.shape[1] * 3
    sums = []
    for c in (counts_a, counts_b):                                   # per-group sums [G, K*3]
        s = np.zeros((G, K3))
        np.add.at(s, gid, np.asarray(c, dtype=np.float64).reshape(len(c), K3))
        sums.append(s)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        if members is None:
            draw = rng.integers(0, G, size=(size, G))                # [size, G]
        else:                                                        # [size, G], G_s draws per stratum
            draw = np.concatenate([m[rng.integers(0, len(m), size=(size, len(m)))] for m in members], axis=1)
        mult = np.zeros((size, G))
        np.add.at(mult, (np.repeat(np.arange(size), G), draw.ravel()), 1.0)
        a = _miou_rows((mult @ sums[0]).reshape(size, -1, 3))
        b = _miou_rows((mult @ sums[1]).reshape(size, -1, 3))
        out[start:start + size] = b - a
    return out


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
