"""Why does category top-1 not improve under Predify-style dynamics? (descriptive val diagnostic)

The category read-out is linear on the concatenated, valid-weighted mean-pooled, standardized
pc1..pc5 features (src.decoder.CategoryReadout): logits = b + sum_l W_l p_l, with p_l [C_l] the
pooled features of layer l. Because it is linear, the logit splits exactly into per-layer parts, and
the pooled features of single layers can be swapped between timesteps. From pooled features of a
clean and a degraded pass (same crops, t = 0..T) this module computes:
- layer swap: top-1 when only layer l is taken from t = T (rest t = 0), and the reverse;
- per-layer contribution to the true-class logit, centred over classes (softmax ignores constant shifts);
- distance of the degraded pooled features to the clean ones at the same t and at t = 0.
Nothing here is chosen or used for the main analysis or its labels.
"""
from __future__ import annotations

import numpy as np
import torch

from src.decoder import downsample_valid, masked_mean
from src.features import FEATURE_CHANNELS, Reps

LAYER_SLICES = tuple(slice(a, a + c) for a, c in
                     zip(np.cumsum((0, *FEATURE_CHANNELS[:-1])).tolist(), FEATURE_CHANNELS))  # into the 1472 dims


def pooled_features(std_reps: Reps, valid: torch.Tensor) -> torch.Tensor:
    """Standardized reps 5 x [B, C_l, H_l, W_l], valid [B, S, S] -> [B, 1472] (exact read-out input)."""
    return torch.cat([masked_mean(f, w) for f, w in zip(std_reps, downsample_valid(valid))], dim=1)


def mixed_logits(W: np.ndarray, b: np.ndarray, p_base: np.ndarray, p_swap: np.ndarray,
                 layers: tuple[int, ...]) -> np.ndarray:
    """Logits [N, n_cat] with the given layers' pooled features from p_swap, the rest from p_base.

    W [n_cat, 1472], b [n_cat], p_base / p_swap [N, 1472]."""
    p = p_base.copy()
    for l in layers:
        p[:, LAYER_SLICES[l]] = p_swap[:, LAYER_SLICES[l]]
    return p @ W.T + b


def true_class_contributions(W: np.ndarray, b: np.ndarray, p: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-layer part of the centred true-class logit [N, 6] (5 layers + bias).

    Centred logit z_y - mean_c z_c; the 6 columns sum to it exactly."""
    Wc = W - W.mean(axis=0, keepdims=True)                                # [n_cat, 1472]
    parts = [np.einsum("nd,nd->n", p[:, s], Wc[labels][:, s]) for s in LAYER_SLICES]
    bias = (b - b.mean())[labels]
    return np.stack([*parts, bias], axis=1)


def layer_distance(p: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """||p_l - ref_l|| / ||ref_l|| per crop and layer: [N, 1472] x2 -> [N, 5]."""
    out = [np.linalg.norm(p[:, s] - ref[:, s], axis=1) / np.maximum(np.linalg.norm(ref[:, s], axis=1), 1e-12)
           for s in LAYER_SLICES]
    return np.stack(out, axis=1)


def swap_table(W: np.ndarray, b: np.ndarray, p0: np.ndarray, pT: np.ndarray, labels: np.ndarray) -> dict:
    """Top-1 of the layer swaps between t = 0 (p0) and t = T (pT), each [N, 1472]."""
    acc = lambda z: float((z.argmax(1) == labels).mean())                # noqa: E731
    n = len(LAYER_SLICES)
    return {"all_t0": acc(mixed_logits(W, b, p0, pT, ())),
            "all_tT": acc(mixed_logits(W, b, p0, pT, tuple(range(n)))),
            "only_layer_at_tT": [acc(mixed_logits(W, b, p0, pT, (l,))) for l in range(n)],
            "all_but_layer_at_tT": [acc(mixed_logits(W, b, p0, pT, tuple(k for k in range(n) if k != l)))
                                    for l in range(n)]}
