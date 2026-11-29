"""Tests for src/decoder.py: shapes, parameter counts, masked pooling, loss, standardizer."""
from __future__ import annotations

import math

import pytest
import torch

from src.decoder import (
    AffordanceDecoder, CategoryReadout, StandardizerFit, affordance_loss, count_parameters,
    downsample_valid, masked_mean,
)
from src.load_predify import REP_SHAPES


def _reps(b: int, seed: int = 0) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.rand(b, *s, generator=g) for s in REP_SHAPES)


@pytest.mark.parametrize("k", [7, 9])
def test_decoder_shapes(k: int) -> None:
    out = AffordanceDecoder(k)(_reps(2))
    assert out.shape == (2, k, 224, 224)


def test_parameter_counts_match_plan() -> None:
    assert count_parameters(AffordanceDecoder(9)) == 94_857
    assert count_parameters(AffordanceDecoder(7)) == 94_727
    assert count_parameters(CategoryReadout(10)) == 14_730
    assert count_parameters(CategoryReadout(17)) == 25_041


def test_category_shapes() -> None:
    valid = torch.ones(2, 224, 224, dtype=torch.bool)
    assert CategoryReadout(10)(_reps(2), downsample_valid(valid)).shape == (2, 10)


def test_masked_mean_hand_case() -> None:
    f = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])        # [1, 1, 2, 2]
    w = torch.tensor([[[[1.0, 0.5], [0.0, 0.0]]]])
    assert masked_mean(f, w).item() == pytest.approx((1 * 1 + 2 * 0.5) / 1.5)


def test_downsample_valid_thin_strip() -> None:
    """224 x 20 strip at columns 102..121: pc5 cells 6 and 7 (cols 96-111, 112-127) are 10/16 valid."""
    valid = torch.zeros(1, 224, 224, dtype=torch.bool)
    valid[0, :, 102:122] = True
    ws = downsample_valid(valid)
    assert [tuple(w.shape[-2:]) for w in ws] == [(224, 224), (112, 112), (56, 56), (28, 28), (14, 14)]
    for w, s in zip(ws, (1, 2, 4, 8, 16)):
        assert w.sum().item() == pytest.approx(224 * 20 / s ** 2)    # area is preserved
    assert ws[4][0, 0, 0].tolist() == pytest.approx([0] * 6 + [0.625, 0.625] + [0] * 6)


def test_pooling_ignores_padding() -> None:
    valid = torch.zeros(1, 224, 224, dtype=torch.bool)
    valid[0, :, :112] = True
    reps = _reps(1)
    reps2 = tuple(r.clone() for r in reps)
    for r in reps2:
        r[..., r.shape[-1] // 2:] = 1e3                       # change only the padded half
    head = CategoryReadout(3)
    w = downsample_valid(valid)
    assert torch.allclose(head(reps, w), head(reps2, w))


def test_loss_hand_value() -> None:
    """logits 0 -> BCE = log 2; 1 class, 4 valid px, 2 positive, p = 0.5: Dice = 1 - (2*1 + 1)/(4 + 1) = 0.4."""
    logits = torch.zeros(1, 1, 2, 3)
    target = torch.tensor([[[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]]])
    valid = torch.tensor([[[True, True, False], [True, True, False]]])
    loss, parts = affordance_loss(logits, target, valid)
    assert parts["bce"] == pytest.approx(math.log(2))
    assert parts["dice"] == pytest.approx(0.4)
    assert loss.item() == pytest.approx(math.log(2) + 0.4)


def test_loss_ignores_invalid_pixels() -> None:
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 3, 8, 8, generator=g, requires_grad=True)
    target = (torch.rand(2, 3, 8, 8, generator=g) > 0.7).float()
    valid = torch.ones(2, 8, 8, dtype=torch.bool)
    valid[:, :, 6:] = False
    loss, _ = affordance_loss(logits, target, valid)
    loss.backward()
    assert torch.all(logits.grad[..., 6:] == 0)
    logits2 = logits.detach().clone()
    target2 = target.clone()
    logits2[..., 6:] = 50.0
    target2[..., 6:] = 1 - target2[..., 6:]
    assert affordance_loss(logits2, target2, valid)[0].item() == pytest.approx(loss.item())


def test_standardizer_on_its_fitting_data() -> None:
    """Weighted mean 0 / std 1 per channel on the fitting data (weights = valid fraction)."""
    valid = torch.zeros(4, 224, 224, dtype=torch.bool)
    valid[:, 16:200, 32:160] = True
    reps = tuple(r * 5 + 3 for r in _reps(4, seed=1))
    fit = StandardizerFit()
    fit.update(tuple(r[:2] for r in reps), valid[:2])                 # two batches
    fit.update(tuple(r[2:] for r in reps), valid[2:])
    z = fit.finalize()(reps)
    for f, w in zip(z, downsample_valid(valid)):
        sw = w.sum()
        mean = (f * w).sum(dim=(0, 2, 3)) / sw
        var = (f ** 2 * w).sum(dim=(0, 2, 3)) / sw - mean ** 2
        assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)
        assert torch.allclose(var, torch.ones_like(var), atol=1e-3)
