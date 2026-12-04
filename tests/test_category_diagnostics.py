"""Hand-checkable tests for src/category_diagnostics.py."""
from __future__ import annotations

import numpy as np
import torch

from src.category_diagnostics import (LAYER_SLICES, layer_distance, mixed_logits, pooled_features, swap_table,
                                      true_class_contributions)
from src.decoder import CategoryReadout, downsample_valid


def _toy(seed: int = 0, n: int = 6, n_cat: int = 3):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n_cat, 1472)), rng.normal(size=n_cat), rng.normal(size=(n, 1472)),
            rng.normal(size=(n, 1472)), rng.integers(0, n_cat, n))


def test_layer_slices_cover_1472() -> None:
    assert LAYER_SLICES[0] == slice(0, 64) and LAYER_SLICES[-1] == slice(960, 1472)


def test_mixed_logits_extremes() -> None:
    W, b, p0, pT, _ = _toy()
    assert np.allclose(mixed_logits(W, b, p0, pT, ()), p0 @ W.T + b)
    assert np.allclose(mixed_logits(W, b, p0, pT, tuple(range(5))), pT @ W.T + b)
    one = mixed_logits(W, b, p0, pT, (2,))                             # only layer 2 changes
    s = LAYER_SLICES[2]
    assert np.allclose(one - (p0 @ W.T + b), (pT[:, s] - p0[:, s]) @ W[:, s].T)


def test_contributions_sum_to_centred_true_logit() -> None:
    W, b, p, _, y = _toy()
    z = p @ W.T + b
    centred = z[np.arange(len(y)), y] - z.mean(1)
    assert np.allclose(true_class_contributions(W, b, p, y).sum(1), centred)


def test_layer_distance_hand_case() -> None:
    ref = np.zeros((1, 1472)); ref[0, 0] = 2.0                         # layer 0 norm 2
    p = ref.copy(); p[0, 0] = 3.0                                     # differs by 1 -> 0.5
    d = layer_distance(p, ref)
    assert np.isclose(d[0, 0], 0.5) and np.all(d[0, 1:] == 0)          # other layers: 0 / clamp -> 0


def test_swap_table_identical_inputs() -> None:
    W, b, p0, _, y = _toy()
    tab = swap_table(W, b, p0, p0, y)
    assert tab["all_t0"] == tab["all_tT"] == tab["only_layer_at_tT"][3] == tab["all_but_layer_at_tT"][1]


def test_pooled_features_match_readout() -> None:
    """Linear on pooled_features == CategoryReadout.forward (exact read-out input)."""
    g = torch.Generator().manual_seed(0)
    reps = tuple(torch.randn(2, c, 224 // s, 224 // s, generator=g)
                 for c, s in zip((64, 128, 256, 512, 512), (1, 2, 4, 8, 16)))
    valid = torch.zeros(2, 224, 224, dtype=torch.bool); valid[:, 20:200, 30:150] = True
    head = CategoryReadout(4)
    ref = head(reps, downsample_valid(valid))
    assert torch.allclose(head.linear(pooled_features(reps, valid)), ref, atol=1e-5)
