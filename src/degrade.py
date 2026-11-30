"""Test-time image degradations: Gate 1 Gaussian noise and the three degradations of the main experiments.

Gate 1 convention (CLAUDE.md; predify2021 manifold_projection/calculate_corr_dists.py
L75-79, L128): N(0, sigma) is added AFTER ImageNet Normalize, in normalized-image
units, without clamping. Upstream reseeds the global RNG every batch; here each
image gets its own CPU generator seeded from its id, so its noise does not depend
on batch size, batch order, device or PC configuration.

Main experiments (CLAUDE.md "Degradation decisions"): gaussian_noise, gaussian_blur, occlusion
act on normalized crops x [B, 3, S, S] and only on `content` [B, S, S] bool (non-padding
pixels); padding stays exactly 0 (ImageNet mean). Severity values: configs/degradations.json.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

SEED_STRIDE = 100_000  # > every image id (ImageNet val_id <= 50,000), so (seed, id) never collide

KINDS = ("gaussian_noise", "gaussian_blur", "occlusion")
NOISE_SEED = 0          # Gate 1 convention
OCCLUSION_SEED = 1      # patch positions; separate from the noise stream
PATCH = 28              # occluder side in px at 224 (= 224 / 8, one pc4 cell)
NOT_COVERED = int(np.iinfo(np.int32).max)   # rank of padding pixels: never occluded


def noise_seed(image_id: int, seed: int = 0) -> int:
    """Generator seed for one image: seed * SEED_STRIDE + image_id."""
    assert 0 <= image_id < SEED_STRIDE, f"image id {image_id} outside [0, {SEED_STRIDE})"
    return seed * SEED_STRIDE + image_id


def seeded_gaussian_noise(image_ids: Sequence[int], shape: tuple[int, ...] = (3, 224, 224),
                          seed: int = 0) -> torch.Tensor:
    """Standard normal noise eps [B, *shape], float32 on CPU, one generator per image."""
    eps = torch.empty(len(image_ids), *shape)
    for i, image_id in enumerate(image_ids):
        gen = torch.Generator().manual_seed(noise_seed(int(image_id), seed))
        eps[i] = torch.randn(shape, generator=gen)
    return eps


def add_gaussian_noise(x: torch.Tensor, eps: torch.Tensor, sigma: float) -> torch.Tensor:
    """x + sigma * eps, no clamping. x, eps: [B, 3, H, W] on the same device.

    The same eps is reused for every sigma, so noise levels differ only in scale.
    """
    assert x.shape == eps.shape, f"{x.shape} != {eps.shape}"
    if sigma == 0:
        return x
    return x + sigma * eps


# ---------- gaussian_noise ----------

def gaussian_noise(x: torch.Tensor, content: torch.Tensor, uids: Sequence[int], sigma: float,
                   seed: int = NOISE_SEED, eps: torch.Tensor | None = None) -> torch.Tensor:
    """x + sigma * eps on content pixels only, no clamp. x [B, 3, S, S], content [B, S, S].

    eps [B, 3, S, S] on x's device (reuse it across sigmas) or None: drawn from the uids."""
    if sigma == 0:
        return x
    if eps is None:
        eps = seeded_gaussian_noise(uids, tuple(x.shape[1:]), seed).to(x.device)
    return torch.where(content[:, None], add_gaussian_noise(x, eps, sigma), x)


# ---------- gaussian_blur ----------

def gaussian_kernel1d(sigma: float) -> torch.Tensor:
    """Normalized 1-D Gaussian [2 * ceil(3 sigma) + 1], float32."""
    r = math.ceil(3 * sigma)
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def _separable_conv(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Per-channel 2-D filter k (x) k as two 1-D convolutions, zero padding, same size. x [N, C, H, W]."""
    c, r = x.shape[1], len(k) // 2
    k = k.to(x.device, x.dtype)
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, r), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(r, 0), groups=c)


def gaussian_blur_masked(x: torch.Tensor, content: torch.Tensor, sigma: float) -> torch.Tensor:
    """Normalized blur over content only: blur(x * c) / blur(c) with c = content, padding back to 0.

    The grey padding never blends into the object border: near the crop edge the kernel is
    renormalized over the content pixels it covers. sigma in pixels of the 224 crop."""
    if sigma == 0:
        return x
    k = gaussian_kernel1d(sigma)
    c = content[:, None].to(x.dtype)                                   # [B, 1, S, S]
    num = _separable_conv(x * c, k)                                    # [B, 3, S, S]
    den = _separable_conv(c, k).clamp_min(1e-6)                        # [B, 1, S, S]
    return torch.where(content[:, None], num / den, torch.zeros_like(x))


# ---------- occlusion ----------

def occlusion_rank(content: np.ndarray, uid: int, patch: int = PATCH, seed: int = OCCLUSION_SEED) -> np.ndarray:
    """Seeded patch sequence of one crop as a rank map [S, S] int32.

    content: [S, S] bool. Patch i (side `patch`) is centred on a content pixel drawn uniformly and
    cut to the content; rank[y, x] = index of the first patch covering that content pixel,
    NOT_COVERED on padding. Patches are drawn until all content is covered, so the masks of all
    severities come from one sequence and are nested."""
    rng = np.random.default_rng(noise_seed(int(uid), seed))
    ys, xs = np.nonzero(content)
    assert len(ys) > 0, "empty content"
    rank = np.full(content.shape, -1, np.int32)                        # -1 = content not covered yet
    left, i, h = len(ys), 0, patch // 2
    while left > 0:
        j = rng.integers(len(ys))
        sl = (slice(max(ys[j] - h, 0), ys[j] - h + patch), slice(max(xs[j] - h, 0), xs[j] - h + patch))
        win, cwin = rank[sl], content[sl]                              # views into rank / content
        new = (win < 0) & cwin
        win[new] = i
        left -= int(new.sum())
        i += 1
        assert i < 1_000_000, "occlusion patch sequence did not converge"
    rank[~content] = NOT_COVERED
    return rank


def occlusion_ranks(content: torch.Tensor, uids: Sequence[int], patch: int = PATCH,
                    seed: int = OCCLUSION_SEED) -> torch.Tensor:
    """content [B, S, S] bool -> rank maps [B, S, S] int32 on CPU, one seeded sequence per uid."""
    c = content.cpu().numpy()
    return torch.from_numpy(np.stack([occlusion_rank(c[b], int(u), patch, seed) for b, u in enumerate(uids)]))


def occlusion_masks(rank: torch.Tensor, p: float) -> tuple[torch.Tensor, torch.Tensor]:
    """rank [B, S, S] -> (occluded [B, S, S] bool on rank's device, coverage [B] float64).

    Uses the first n patches of each crop, n = smallest number with covered share >= p (0 for p = 0)."""
    assert 0 <= p <= 1, p
    occ = torch.zeros(rank.shape, dtype=torch.bool, device=rank.device)
    cover = torch.zeros(len(rank), dtype=torch.float64)
    if p == 0:
        return occ, cover
    for b in range(len(rank)):
        r = rank[b][rank[b] != NOT_COVERED].long()                     # [n_content]
        cum = torch.bincount(r).cumsum(0)                              # [n_patches] covered after patch i
        n = int((cum < p * len(r)).sum()) + 1                          # first patch index reaching p, + 1
        occ[b] = rank[b] < n
        cover[b] = cum[n - 1].item() / len(r)
    return occ, cover


def apply_occlusion(x: torch.Tensor, occ: torch.Tensor) -> torch.Tensor:
    """Set occluded pixels to 0 (ImageNet mean after Normalize). x [B, 3, S, S], occ [B, S, S]."""
    return torch.where(occ[:, None], torch.zeros_like(x), x)


# ---------- single entry point ----------

def degrade(x: torch.Tensor, content: torch.Tensor, uids: Sequence[int], kind: str, param: float,
            eps: torch.Tensor | None = None, rank: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply one degradation -> (x' [B, 3, S, S], occluded [B, S, S] bool or None).

    kind "none" returns x unchanged. eps (noise) and rank (occlusion, on x's device) may be
    precomputed once per batch and reused for every severity; otherwise drawn from the uids."""
    if kind == "none":
        return x, None
    if kind == "gaussian_noise":
        return gaussian_noise(x, content, uids, param, eps=eps), None
    if kind == "gaussian_blur":
        return gaussian_blur_masked(x, content, param), None
    if kind == "occlusion":
        if rank is None:
            rank = occlusion_ranks(content, uids).to(x.device)
        occ, _ = occlusion_masks(rank, param)
        return apply_occlusion(x, occ), occ
    raise ValueError(f"unknown degradation {kind!r}: use 'none' or one of {KINDS}")
