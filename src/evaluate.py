"""Read out every trained seed from ONE PVGG16 pass per (image, condition, PC variant), t = 0..T.

CLAUDE.md compute rule: the backbone runs once per batch and timestep; all decoder seeds and
category heads read the same reps. Per crop and class we keep TP / FP / FN (and the same with
predictions restricted to the oracle silhouette), so every metric, breakdown and bootstrap can
be recomputed later from counts.npz without the model.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.baselines import object_mask_counts, silhouette
from src.decoder import AffordanceDecoder, CategoryReadout, FeatureStandardizer, downsample_valid
from src.gate1 import _per_image_norm as per_image_norm
from src.load_predify import N_PCODERS, iterate_timesteps
from src.metrics import pixel_counts, weighted_fbeta_crop


@dataclass
class Heads:
    seeds: list[int]
    std: FeatureStandardizer
    decoders: list[nn.Module]
    categories: list[nn.Module] | None     # None when the run has no category read-out


def load_heads(train_dir: Path, cfg: dict, device: torch.device) -> Heads:
    """Load the standardizer and every seed's best decoder / category head of a training run."""
    std = FeatureStandardizer()
    std.load_state_dict(torch.load(train_dir / "standardizer.pt", map_location="cpu", weights_only=True)["state_dict"])
    decoders, cats = [], []
    for seed in cfg["seeds"]:
        d = AffordanceDecoder(cfg["num_affordances"], cfg["decoder_config"]["hidden_dim"])
        d.load_state_dict(torch.load(train_dir / f"seed{seed}" / "decoder.pt", map_location="cpu", weights_only=True))
        decoders.append(d.to(device).eval())
        if cfg["num_categories"]:
            c = CategoryReadout(cfg["num_categories"])
            c.load_state_dict(torch.load(train_dir / f"seed{seed}" / "category.pt", map_location="cpu", weights_only=True))
            cats.append(c.to(device).eval())
    return Heads(list(cfg["seeds"]), std.to(device).eval(), decoders, cats if cfg["num_categories"] else None)


def _log_progress(i_batch: int, n_batches: int, row: int, n: int, elapsed: float,
                  first: tuple[float, int], device: torch.device) -> None:
    """One line: batches, crops, elapsed, s/image overall and after batch 1 (excludes worker start), GPU memory."""
    rate = elapsed / row
    steady = (elapsed - first[0]) / (row - first[1]) if row > first[1] else float("nan")
    mem = ""
    if device.type == "cuda":
        mem = (f" | GPU max allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
               f"reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB")
    print(f"batch {i_batch}/{n_batches} | {row}/{n} crops | {elapsed:.1f} s | {rate:.3f} s/image "
          f"({steady:.3f} after batch 1){mem}", flush=True)


@dataclass
class EvalRecords:
    counts: np.ndarray              # [S, T+1, N, K, 3] int32  TP, FP, FN
    counts_sil: np.ndarray          # [S, T+1, N, K, 3] int32  predictions restricted to the oracle silhouette
    cat_logits: np.ndarray | None   # [S, T+1, N, n_cat] float32
    object_mask_counts: np.ndarray  # [N, K, 3] int32 (labels only)
    category: np.ndarray            # [N]
    gt_pixels: np.ndarray           # [N, K]
    valid_pixels: np.ndarray        # [N]
    ids: np.ndarray                 # [N] str
    groups: np.ndarray              # [N] str
    drift: np.ndarray | None        # [T+1, n_drift, 5] ||rep(t) - rep(0)|| / ||rep(0)|| (Gate 1 definition)
    drift_rows: np.ndarray | None   # [n_drift] dataset row of each drift crop
    fbw: np.ndarray | None          # [S, len(fbw_ts), N, K] weighted F-beta (NaN: class absent)
    fbw_ts: np.ndarray | None       # timesteps of fbw
    seconds: float
    counts_occluded: np.ndarray | None = None   # [S, T+1, N, K, 3] counts on valid & occluded pixels (occlusion only)
    counts_visible: np.ndarray | None = None    # [S, T+1, N, K, 3] counts on valid & not occluded pixels
    occluded_share: np.ndarray | None = None    # [N] occluded share of content pixels


# (x [B, 3, S, S] on device, batch dict) -> (degraded x, occluded [B, S, S] bool or None)
DegradeFn = Callable[[torch.Tensor, dict], tuple[torch.Tensor, "torch.Tensor | None"]]


@torch.no_grad()
def run_condition(net: nn.Module, heads: Heads, loader: DataLoader, T: int, device: torch.device,
                  threshold_logit: float = 0.0, chunk: int = 4, drift_stride: int | None = 10,
                  fbw_ts: tuple[int, ...] = (), log_every: int = 0,
                  degrade_fn: DegradeFn | None = None) -> EvalRecords:
    """One PVGG16 pass t = 0..T over `loader`, every seed read out from the same reps.

    degrade_fn: applied to each batch on the device before the backbone (None = clean). Targets and
    valid stay unchanged; if it returns an occlusion mask, counts are also split into occluded / visible.

    fbw_ts: timesteps at which the weighted F-beta (CPU, ~12 ms per map) is also computed.
    log_every: print a progress line every this many batches (0 = silent)."""
    n = len(loader.dataset)
    S = len(heads.decoders)
    K = heads.decoders[0].head.out_channels
    counts = np.zeros((S, T + 1, n, K, 3), np.int32)
    counts_sil = np.zeros_like(counts)
    n_cat = heads.categories[0].linear.out_features if heads.categories else 0
    cat_logits = np.zeros((S, T + 1, n, n_cat), np.float32) if heads.categories else None
    om, cats, gt_px, val_px = np.zeros((n, K, 3), np.int32), np.zeros(n, np.int64), np.zeros((n, K), np.int64), np.zeros(n, np.int64)
    ids, groups, drift_batches, drift_rows = [], [], [], []
    fbw = np.full((S, len(fbw_ts), n, K), np.nan, np.float32) if fbw_ts else None
    counts_occ = counts_vis = occ_share = None
    row, start = 0, time.perf_counter()
    first: tuple[float, int] | None = None                                  # (seconds, crops) after batch 1
    for i_batch, batch in enumerate(loader, start=1):
        x, target, valid = batch["image"].to(device), batch["target"].to(device), batch["valid"].to(device)
        b = len(x)
        rows = slice(row, row + b)
        occ = None
        if degrade_fn is not None:
            x, occ = degrade_fn(x, batch)                                     # [B, 3, S, S], [B, S, S] | None
        if occ is not None and counts_occ is None:
            counts_occ, counts_vis, occ_share = np.zeros_like(counts), np.zeros_like(counts), np.zeros(n)
        if occ is not None:
            content = batch["content"].to(device)
            occ_share[rows] = ((occ & content).sum(dim=(1, 2)) / content.sum(dim=(1, 2))).cpu().numpy()
        sil = silhouette(target, valid)                                       # [B, S, S]
        om[rows] = object_mask_counts(target, valid).cpu().numpy()
        cats[rows] = batch["category"].numpy()
        gt_px[rows] = ((target > 0.5) & valid[:, None]).sum(dim=(2, 3)).cpu().numpy()
        val_px[rows] = valid.sum(dim=(1, 2)).cpu().numpy()
        ids += list(batch["id"])
        groups += list(batch["group"])
        sel = [i for i in range(b) if drift_stride and (row + i) % drift_stride == 0]
        ref, ref_norm, steps = None, None, []
        for t, _, reps in iterate_timesteps(net, x, T):                       # reps: 5 x [B, C_i, H_i, W_i]
            for c0 in range(0, b, chunk):
                c = slice(c0, min(c0 + chunk, b))
                z = heads.std(tuple(r[c] for r in reps))
                w = downsample_valid(valid[c])
                r_out = slice(row + c.start, row + c.stop)
                for s, dec in enumerate(heads.decoders):
                    logits = dec(z)                                           # [b_c, K, 224, 224]
                    counts[s, t, r_out] = pixel_counts(logits, target[c], valid[c], threshold_logit).cpu().numpy()
                    counts_sil[s, t, r_out] = pixel_counts(logits, target[c], valid[c], threshold_logit,
                                                           region=sil[c]).cpu().numpy()
                    if occ is not None:
                        v = valid[c]
                        counts_occ[s, t, r_out] = pixel_counts(logits, target[c], v & occ[c], threshold_logit).cpu().numpy()
                        counts_vis[s, t, r_out] = pixel_counts(logits, target[c], v & ~occ[c], threshold_logit).cpu().numpy()
                    if heads.categories:
                        cat_logits[s, t, r_out] = heads.categories[s](z, w).cpu().numpy()
                    if t in fbw_ts:
                        prob = torch.sigmoid(logits).cpu().numpy()                  # [b_c, K, 224, 224]
                        tg, vl = target[c].cpu().numpy(), valid[c].cpu().numpy()
                        for j in range(len(prob)):
                            fbw[s, fbw_ts.index(t), row + c.start + j] = weighted_fbeta_crop(prob[j], tg[j], vl[j])
            if sel:
                cur = [r[sel] for r in reps]
                if t == 0:
                    ref, ref_norm = cur, [per_image_norm(r) for r in cur]
                steps.append(torch.stack([per_image_norm(a - r0) / n0 for a, r0, n0 in zip(cur, ref, ref_norm)], dim=1))
        if sel:
            drift_batches.append(torch.stack(steps).cpu())                    # [T+1, n_sel, 5]
            drift_rows += [row + i for i in sel]
        row += b
        if log_every:
            first = first or (time.perf_counter() - start, row)
            if i_batch % log_every == 0 or row == n:
                _log_progress(i_batch, len(loader), row, n, time.perf_counter() - start, first, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    assert row == n
    drift = torch.cat(drift_batches, dim=1).numpy() if drift_batches else None
    assert drift is None or drift.shape[2] == N_PCODERS
    return EvalRecords(counts, counts_sil, cat_logits, om, cats, gt_px, val_px, np.array(ids), np.array(groups),
                       drift, np.array(drift_rows, np.int64) if drift_rows else None, fbw,
                       np.array(fbw_ts, np.int64) if fbw_ts else None, time.perf_counter() - start,
                       counts_occ, counts_vis, occ_share)
