"""Tests for src/filters.py (CPU). Run with: python -m pytest tests/test_filters.py -v"""
import json
from pathlib import Path

import numpy as np
import torch

from src.filters import apply_filter, filter_grid, select_point, unsharp_mask

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "experiments.json").read_text())["filters"]


def _batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 3, 32, 32, generator=g)
    content = torch.zeros(2, 32, 32, dtype=torch.bool)
    content[0, 4:28, 8:24] = True
    content[1, 10:20, 2:30] = True
    return torch.where(content[:, None], x, torch.zeros_like(x)), content


def test_grids_start_with_no_filter_and_have_the_configured_size() -> None:
    noise, blur = filter_grid("gaussian_noise", CFG), filter_grid("gaussian_blur", CFG)
    assert len(noise) == 13 and noise[0] == {"sigma": 0.0} and noise[-1] == {"sigma": 3.0}
    assert len(blur) == 1 + 12 * 3 and blur[0]["amount"] == 0.0
    assert [p["amount"] for p in blur[1:4]] == [0.25] * 3 and [p["sigma"] for p in blur[1:4]] == [1.0, 2.0, 4.0]


def test_no_filter_points_are_identity() -> None:
    x, c = _batch()
    assert torch.equal(apply_filter(x, c, "gaussian_noise", {"sigma": 0.0}), x)
    assert torch.equal(apply_filter(x, c, "gaussian_blur", {"sigma": 0.0, "amount": 0.0}), x)
    assert torch.equal(unsharp_mask(x, c, 2.0, 0.0), x)


def test_padding_stays_zero() -> None:
    x, c = _batch(1)
    for kind, p in (("gaussian_noise", {"sigma": 1.5}), ("gaussian_blur", {"sigma": 2.0, "amount": 1.5})):
        y = apply_filter(x, c, kind, p)
        assert torch.all(y[~c[:, None].expand_as(y)] == 0)


def test_constant_object_is_unchanged_by_both_filters() -> None:
    # Masked blur of a constant region is that constant (renormalized at the crop edge), so
    # x - blur(x) = 0 and the unsharp mask changes nothing either.
    _, c = _batch()
    x = torch.where(c[:, None], torch.full((2, 3, 32, 32), 0.7), torch.zeros(2, 3, 32, 32))
    assert torch.allclose(apply_filter(x, c, "gaussian_noise", {"sigma": 2.0}), x, atol=1e-5)
    assert torch.allclose(apply_filter(x, c, "gaussian_blur", {"sigma": 2.0, "amount": 2.0}), x, atol=1e-5)


def test_select_point_takes_first_of_ties() -> None:
    assert select_point(np.array([0.5, 0.7, 0.7, 0.6])) == 1
    assert select_point(np.array([0.5, 0.5])) == 0
