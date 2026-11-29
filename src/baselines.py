"""Baselines that need no model. Object-mask oracle (CLAUDE.md "Data decisions"):

silhouette = union of the crop's labelled pixels (valid & any affordance). Every affordance
present in the crop's target is predicted over the whole silhouette; absent affordances are
predicted nowhere. Per crop and class: TP = |part_k|, FP = |silhouette| - |part_k|, FN = 0.
It knows the object extent and which affordances are present, only not where each part is.
"""
from __future__ import annotations

import torch


def silhouette(target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """target [B, K, S, S] {0, 1}, valid [B, S, S] bool -> [B, S, S] bool (labelled pixels)."""
    return valid & (target > 0.5).any(dim=1)


def object_mask_counts(target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Oracle TP / FP / FN per crop and class -> [B, K, 3] int64 (same layout as metrics.pixel_counts)."""
    sil = silhouette(target, valid)                                        # [B, S, S]
    part = ((target > 0.5) & valid[:, None]).sum(dim=(2, 3))               # [B, K]
    present = part > 0
    sil_px = sil.sum(dim=(1, 2))[:, None].expand_as(part)                  # [B, K]
    tp = part
    fp = torch.where(present, sil_px - part, torch.zeros_like(part))
    fn = torch.zeros_like(part)
    return torch.stack([tp, fp, fn], dim=-1).to(torch.int64)
