"""Segmentation and category metrics (CLAUDE.md "Metrics").

Per crop and class we count TP / FP / FN pixels (torch, on the model device); every score is
computed afterwards from counts SUMMED over the whole split (numpy), never by averaging
per-crop scores. Pixels with valid == False (padding, ignore) are left out everywhere.
Background has no channel, so mIoU is the mean over the K affordances only.
"""
from __future__ import annotations

import numpy as np
import torch

TP, FP, FN = 0, 1, 2   # last axis of every counts array


def pixel_counts(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                 threshold_logit: float = 0.0, region: torch.Tensor | None = None) -> torch.Tensor:
    """TP / FP / FN per crop and class -> [B, K, 3] int64.

    logits, target: [B, K, S, S] (target in {0, 1}); valid: [B, S, S] bool.
    A pixel is predicted positive iff logit > threshold_logit (sigmoid > 0.5 for 0).
    region: optional [B, S, S] bool; predictions outside it are set to negative
    (used for the decoder restricted to the oracle silhouette).
    """
    pred = logits > threshold_logit                                   # [B, K, S, S]
    if region is not None:
        pred = pred & region[:, None]
    gt = target > 0.5
    v = valid[:, None]                                                # [B, 1, S, S]
    tp = (pred & gt & v).sum(dim=(2, 3))
    fp = (pred & ~gt & v).sum(dim=(2, 3))
    fn = (~pred & gt & v).sum(dim=(2, 3))
    return torch.stack([tp, fp, fn], dim=-1).to(torch.int64)          # [B, K, 3]


def iou_f1(summed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """summed: [..., K, 3] counts summed over crops -> (IoU [..., K], F1 [..., K]).

    A class with TP + FP + FN = 0 (absent and never predicted) gets NaN.
    """
    c = np.asarray(summed, dtype=np.float64)
    tp, fp, fn = c[..., TP], c[..., FP], c[..., FN]
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), np.nan)
        f1 = np.where(tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return iou, f1


def nanmean_last(x: np.ndarray) -> np.ndarray:
    """Mean over the last axis ignoring NaN (classes left out); NaN if all are NaN."""
    x = np.asarray(x, dtype=np.float64)
    n = (~np.isnan(x)).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.nansum(x, axis=-1) / np.maximum(n, 1), np.nan)


def miou_from_counts(counts: np.ndarray) -> float:
    """counts: [N, K, 3] per crop -> mIoU over affordances (sum over crops first)."""
    iou, _ = iou_f1(np.asarray(counts).sum(axis=0))
    return float(nanmean_last(iou))


def segmentation_scores(counts: np.ndarray, names: tuple[str, ...]) -> dict:
    """counts: [N, K, 3] -> dict with mIoU, mean F1, per-class IoU / F1 and summed counts."""
    summed = np.asarray(counts).sum(axis=0)                           # [K, 3]
    iou, f1 = iou_f1(summed)
    return {
        "miou": float(nanmean_last(iou)), "mean_f1": float(nanmean_last(f1)),
        "n_classes_used": int((~np.isnan(iou)).sum()),
        "iou": {n: (None if np.isnan(v) else float(v)) for n, v in zip(names, iou)},
        "f1": {n: (None if np.isnan(v) else float(v)) for n, v in zip(names, f1)},
        "counts": {n: [int(x) for x in row] for n, row in zip(names, summed)},
    }


def _gaussian_kernel(size: int = 7, sigma: float = 5.0) -> np.ndarray:
    """MATLAB fspecial('gaussian', size, sigma): normalized to sum 1."""
    r = np.arange(size) - (size - 1) / 2
    g = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def weighted_fbeta(fg: np.ndarray, gt: np.ndarray) -> float:
    """Weighted F-measure F^w_beta, beta = 1 (Margolin, Zelnik-Manor & Tal, CVPR 2014; WFb.m).

    fg: [H, W] prediction in [0, 1] (sigmoid map); gt: [H, W] bool. NaN if gt is empty.
    Errors E = |fg - gt| are (1) smoothed with a 7x7, sigma 5 Gaussian after copying each
    background pixel's error from its nearest foreground pixel (pixel dependency; only used
    where it lowers a foreground error) and (2) background errors are weighted by
    2 - exp(log(0.5) / 5 * distance to the foreground) (pixel importance).
    """
    from scipy.ndimage import correlate, distance_transform_edt

    gt = np.asarray(gt, bool)
    if not gt.any():
        return float("nan")
    eps = np.finfo(np.float64).eps
    e = np.abs(np.asarray(fg, np.float64) - gt)
    dst, idx = distance_transform_edt(~gt, return_indices=True)     # distance / index of nearest gt pixel
    et = e[idx[0], idx[1]]                                           # == e on gt, nearest-gt error elsewhere
    ea = correlate(et, _gaussian_kernel(), mode="constant", cval=0.0)
    min_e_ea = np.where(gt & (ea < e), ea, e)
    b = np.where(gt, 1.0, 2.0 - np.exp(np.log(0.5) / 5.0 * dst))
    ew = min_e_ea * b
    tpw = gt.sum() - ew[gt].sum()
    fpw = ew[~gt].sum()
    r = 1.0 - ew[gt].mean()
    p = tpw / (eps + tpw + fpw)
    return float(2 * r * p / (eps + r + p))


def weighted_fbeta_crop(prob: np.ndarray, target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """prob, target [K, S, S], valid [S, S] -> F^w per class [K] (NaN where the class is absent).

    Maps are first cut to the valid rectangle, so padding takes no part (literature protocol:
    one score per image and affordance present, averaged over images later).
    """
    rows, cols = np.nonzero(valid.any(axis=1))[0], np.nonzero(valid.any(axis=0))[0]
    sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    gt = (target > 0.5) & valid
    return np.array([weighted_fbeta(prob[k][sl], gt[k][sl]) for k in range(prob.shape[0])])


def top1_correct(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """logits [..., N, C], labels [N] -> bool [..., N] (argmax == label)."""
    return np.asarray(logits).argmax(axis=-1) == np.asarray(labels)
