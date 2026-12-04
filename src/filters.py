"""Filter baseline (CLAUDE.md "Main experiment decisions", control 5): clean up the degraded image, then t = 0.

- gaussian_noise -> masked Gaussian blur (denoising), sigma in px at 224.
- gaussian_blur  -> masked unsharp mask x + a (x - blur_s(x)) (sharpening).
- occlusion      -> no filter (n/a).
Both act on content pixels only (blur renormalized over content, src.degrade.gaussian_blur_masked);
padding stays 0. Grids come from configs/experiments.json "filters"; every grid starts with the
"no filter" point and is ordered from weakest to strongest, so argmax with ties -> weakest filter.
"""
from __future__ import annotations

import numpy as np
import torch

from src.degrade import gaussian_blur_masked

FILTERED_KINDS = ("gaussian_noise", "gaussian_blur")


def unsharp_mask(x: torch.Tensor, content: torch.Tensor, sigma: float, amount: float) -> torch.Tensor:
    """x + amount * (x - masked_blur(x, sigma)) on content, 0 on padding. x [B, 3, S, S], content [B, S, S]."""
    if amount == 0 or sigma == 0:
        return x
    sharp = x + amount * (x - gaussian_blur_masked(x, content, sigma))
    return torch.where(content[:, None], sharp, torch.zeros_like(x))


def _steps(spec: dict) -> list[float]:
    """{"start", "stop", "step"} -> inclusive list, rounded to avoid float drift."""
    n = int(round((spec["stop"] - spec["start"]) / spec["step"]))
    return [round(spec["start"] + i * spec["step"], 6) for i in range(n + 1)]


def filter_grid(kind: str, cfg: dict) -> list[dict]:
    """Filter parameter points for one degradation kind, weakest first; the first point is 'no filter'.

    cfg: configs/experiments.json["filters"]."""
    spec = cfg[kind]
    if kind == "gaussian_noise":
        return [{"sigma": s} for s in _steps(spec["sigma_px"])]
    if kind == "gaussian_blur":                   # amount 0 = no filter for every sigma -> listed once
        amounts = [a for a in _steps(spec["amount"]) if a > 0]
        return [{"sigma": 0.0, "amount": 0.0}] + [{"sigma": float(s), "amount": a}
                                                  for a in amounts for s in sorted(spec["sigma_px"])]
    raise ValueError(f"no filter for {kind!r}")


def apply_filter(x: torch.Tensor, content: torch.Tensor, kind: str, params: dict) -> torch.Tensor:
    """Filter a degraded batch with one grid point of `kind`'s filter."""
    if kind == "gaussian_noise":
        return gaussian_blur_masked(x, content, params["sigma"])
    if kind == "gaussian_blur":
        return unsharp_mask(x, content, params["sigma"], params["amount"])
    raise ValueError(f"no filter for {kind!r}")


def select_point(scores: np.ndarray) -> int:
    """Index of the best grid point; ties -> the first (= weakest) one. scores [P]."""
    return int(np.argmax(np.asarray(scores)))
