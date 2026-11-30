"""Tests for src/degrade.py. Run with: python -m pytest tests/test_degrade.py -v"""
import math

import numpy as np
import pytest
import torch

from src.degrade import (
    NOT_COVERED, PATCH, SEED_STRIDE, add_gaussian_noise, apply_occlusion, degrade, gaussian_blur_masked,
    gaussian_kernel1d, gaussian_noise, noise_seed, occlusion_masks, occlusion_rank, occlusion_ranks,
    seeded_gaussian_noise,
)
from src.metrics import pixel_counts


def test_noise_seed_values() -> None:
    assert noise_seed(59) == 59
    assert noise_seed(59, seed=2) == 2 * SEED_STRIDE + 59
    with pytest.raises(AssertionError):
        noise_seed(SEED_STRIDE)


def test_same_id_same_noise_regardless_of_batch() -> None:
    a = seeded_gaussian_noise([7, 3, 11], shape=(3, 8, 8))   # [3, 3, 8, 8]
    b = seeded_gaussian_noise([11, 7], shape=(3, 8, 8))      # other batch, other order
    assert torch.equal(a[0], b[1]) and torch.equal(a[2], b[0])


def test_matches_a_plain_generator() -> None:
    expected = torch.randn((3, 8, 8), generator=torch.Generator().manual_seed(42))
    assert torch.equal(seeded_gaussian_noise([42], shape=(3, 8, 8))[0], expected)


def test_different_ids_or_seeds_differ() -> None:
    eps = seeded_gaussian_noise([1, 2], shape=(3, 8, 8))
    assert not torch.equal(eps[0], eps[1])
    assert not torch.equal(eps[0], seeded_gaussian_noise([1], shape=(3, 8, 8), seed=1)[0])


def test_standard_normal_moments() -> None:
    eps = seeded_gaussian_noise([5], shape=(3, 224, 224))    # 150,528 samples
    assert eps.dtype == torch.float32
    assert abs(eps.mean().item()) < 0.01 and abs(eps.std().item() - 1) < 0.01


def test_add_noise_scales_and_does_not_clamp() -> None:
    x = torch.full((1, 3, 2, 2), 2.0)
    eps = torch.ones(1, 3, 2, 2)
    assert add_gaussian_noise(x, eps, 0.0) is x
    assert torch.equal(add_gaussian_noise(x, eps, 0.5), torch.full_like(x, 2.5))
    assert torch.equal(add_gaussian_noise(x, -eps, 10.0), torch.full_like(x, -8.0))  # no clamp


# ---------- main-experiment degradations (CLAUDE.md "Degradation decisions") ----------

S = 64


def _content(top: int, bottom: int, left: int = 0, right: int = S) -> torch.Tensor:
    """[S, S] bool rectangle rows top..bottom-1, cols left..right-1 (the rest = padding)."""
    c = torch.zeros(S, S, dtype=torch.bool)
    c[top:bottom, left:right] = True
    return c


def _crops() -> tuple[torch.Tensor, torch.Tensor]:
    """Two crops [2, 3, S, S] with padding 0: a wide one (rows 16..47) and a full one."""
    content = torch.stack([_content(16, 48), _content(0, S)])          # [2, S, S]
    x = torch.randn(2, 3, S, S, generator=torch.Generator().manual_seed(0))
    return x * content[:, None], content


def test_noise_only_on_content_and_batch_independent() -> None:
    x, content = _crops()
    y = gaussian_noise(x, content, [5, 9], 0.5)
    assert torch.equal(y[:, :, ~content[0]][0], x[:, :, ~content[0]][0])   # padding unchanged (0)
    assert (y[0][:, ~content[0]] == 0).all()
    eps = seeded_gaussian_noise([5, 9], shape=(3, S, S))
    assert torch.allclose(y[0][:, content[0]], (x[0] + 0.5 * eps[0])[:, content[0]])
    alone = gaussian_noise(x[1:], content[1:], [9], 0.5)                 # other batch
    assert torch.equal(alone[0], y[1])
    assert gaussian_noise(x, content, [5, 9], 0.0) is x


def test_kernel_length_and_sum() -> None:
    for sigma, length in [(0.5, 5), (1.0, 7), (2.5, 17), (16.0, 97)]:
        k = gaussian_kernel1d(sigma)
        assert len(k) == length == 2 * math.ceil(3 * sigma) + 1
        assert abs(k.sum().item() - 1) < 1e-6 and k.argmax().item() == length // 2


def test_blur_identity_constant_and_padding() -> None:
    x, content = _crops()
    assert gaussian_blur_masked(x, content, 0.0) is x
    const = 1.7 * content[:, None].float().expand(2, 3, S, S)            # constant on content, 0 on pad
    y = gaussian_blur_masked(const, content, 4.0)
    assert torch.allclose(y[:, :, content[0]][0], torch.full_like(y[:, :, content[0]][0], 1.7), atol=1e-5)
    assert torch.allclose(y[1], const[1], atol=1e-5)                    # also at the outer image border
    assert (y[0][:, ~content[0]] == 0).all()                            # padding stays 0, no grey bleeding


def test_blur_impulse_gives_kernel_values() -> None:
    x = torch.zeros(1, 3, S, S)
    x[0, :, 32, 32] = 1.0
    content = torch.ones(1, S, S, dtype=torch.bool)
    sigma = 1.5
    k = gaussian_kernel1d(sigma)                                        # [11], centre index 5
    y = gaussian_blur_masked(x, content, sigma)
    r = len(k) // 2
    assert torch.allclose(y[0, 0, 32 - r:33 + r, 32 - r:33 + r], torch.outer(k, k), atol=1e-7)
    assert abs(y[0, 0].sum().item() - 1) < 1e-5


def test_occlusion_rank_covers_content_only_and_is_seeded() -> None:
    c = _content(20, 30).numpy()                                         # thin crop: 10 rows < PATCH
    r = occlusion_rank(c, uid=3)
    assert (r[~c] == NOT_COVERED).all() and (r[c] >= 0).all() and (r[c] < NOT_COVERED).all()
    assert np.array_equal(r, occlusion_rank(c, uid=3))
    assert not np.array_equal(r, occlusion_rank(c, uid=4))


@pytest.mark.parametrize("top, bottom", [(16, 48), (0, S), (20, 30)])
def test_occlusion_coverage_nested_and_fill(top: int, bottom: int) -> None:
    content = _content(top, bottom)[None]                                # [1, S, S]
    area = int(content.sum())
    rank = occlusion_ranks(content, [11])
    prev = torch.zeros_like(content)
    for p in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        occ, cover = occlusion_masks(rank, p)
        assert not occ[~content].any()                                   # only content
        share = occ.sum().item() / area
        assert share == pytest.approx(cover[0].item())
        assert p <= share <= min(1.0, p + PATCH * PATCH / area) + 1e-12  # overshoot <= one patch
        assert (occ | ~prev).all() and (prev <= occ).all()               # nested: earlier mask inside
        prev = occ
    assert occ[content].all()                                            # p = 1 covers everything
    assert not occlusion_masks(rank, 0.0)[0].any()


def test_occlusion_apply_and_batch_independence() -> None:
    x, content = _crops()
    y, occ = degrade(x, content, [5, 9], "occlusion", 0.4)
    assert (y[:, :, :, :][occ[:, None].expand_as(y)] == 0).all()         # fill 0 (ImageNet mean)
    assert torch.equal(y[~occ[:, None].expand_as(y)], x[~occ[:, None].expand_as(x)])
    y1, occ1 = degrade(x[1:], content[1:], [9], "occlusion", 0.4)        # other batch
    assert torch.equal(occ1[0], occ[1]) and torch.equal(y1[0], y[1])
    assert torch.equal(apply_occlusion(x, torch.zeros_like(occ)), x)


def test_occluded_plus_visible_counts_equal_all() -> None:
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(2, 3, S, S, generator=g)
    target = (torch.rand(2, 3, S, S, generator=g) > 0.7).float()
    _, content = _crops()
    valid = content.clone()
    valid[0, 20, :10] = False                                            # some ignore pixels inside content
    _, occ = degrade(torch.zeros(2, 3, S, S), content, [5, 9], "occlusion", 0.5)
    both = pixel_counts(logits, target, valid & occ) + pixel_counts(logits, target, valid & ~occ)
    assert torch.equal(both, pixel_counts(logits, target, valid))


def test_degrade_entry_point() -> None:
    x, content = _crops()
    assert degrade(x, content, [5, 9], "none", 0.0) == (x, None)
    y, occ = degrade(x, content, [5, 9], "gaussian_noise", 0.3)
    assert occ is None and torch.equal(y, gaussian_noise(x, content, [5, 9], 0.3))
    y, _ = degrade(x, content, [5, 9], "gaussian_blur", 2.0)
    assert torch.equal(y, gaussian_blur_masked(x, content, 2.0))
    with pytest.raises(ValueError):
        degrade(x, content, [5, 9], "jpeg", 1.0)
