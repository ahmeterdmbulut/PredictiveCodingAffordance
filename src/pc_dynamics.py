"""Trace the Predify-style dynamics of a few val crops over t = 0..T (notebook 05, descriptive only).

For each crop and condition, every timestep records (decoder seed `seed_idx` only):
- pcoder1.prd: the feedback's prediction of the network input (64 -> 3 channels, target = the input
  actually given to the network, i.e. the DEGRADED image under a degradation;
  external/predify2021/predify2021/model_factory/pvgg16_shared.py L14-18);
- per PCoder: drift ||rep(t) - rep(0)|| / ||rep(0)|| and the distance of the degraded rep to the clean
  rep at the same t and at t = 0 (||rep(t) - rep_clean(t')|| / ||rep_clean(t')||), Gate 1 norm;
- affordance prediction: per-pixel strongest class with sigmoid > 0.5, the sigmoid map of the crop's
  smallest labelled part, TP / FP / FN per class (also on occluded / visible pixels);
- category softmax of the true class and the top-1 prediction.
Heavy work only; drawing happens in notebook cells. Nothing here is chosen or reported as a result.
"""
from __future__ import annotations

import numpy as np
import torch

from src.decoder import downsample_valid
from src.degrade import degrade
from src.evaluate import Heads
from src.load_predify import IMAGENET_MEAN, IMAGENET_STD, N_PCODERS, iterate_timesteps
from src.metrics import pixel_counts

NO_CLASS = 255                                     # pred_map value where no class has sigmoid > 0.5


def rel_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """||a - b|| / ||b|| per image (Frobenius over all non-batch dims). a, b [B, ...] -> [B]."""
    diff = (a - b).flatten(1).norm(dim=1)
    return diff / b.flatten(1).norm(dim=1).clamp_min(1e-12)


def denormalize(x: torch.Tensor) -> np.ndarray:
    """Normalized image [3, S, S] -> RGB [S, S, 3] float in [0, 1] (clipped) for display."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=x.device)[:, None, None]
    return (x * std + mean).clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def select_crops(gt_pixels: np.ndarray, ids: np.ndarray, groups: np.ndarray, per_group: dict[str, int],
                 seed: int = 0, one_per_tool: bool = False) -> list[int]:
    """Seeded crop rows with >= 2 labelled affordances (labels only, no predictions).

    per_group: e.g. {"imagenet": 2, "lab": 2} (IIT-AFF) or {"umd": 2}. one_per_tool (UMD): draw
    distinct tools first, then one frame of each tool."""
    rng = np.random.default_rng(seed)
    eligible = (gt_pixels > 0).sum(axis=1) >= 2
    rows = []
    for g, k in per_group.items():
        cand = np.flatnonzero(eligible & (groups == g))
        if one_per_tool:
            tools = np.array([i.rsplit("/", 1)[0] for i in ids[cand]])
            chosen = rng.choice(np.unique(tools), size=k, replace=False)
            rows += [int(rng.choice(cand[tools == t])) for t in sorted(chosen)]
        else:
            rows += sorted(int(r) for r in rng.choice(cand, size=k, replace=False))
    return rows


@torch.no_grad()
def trace_crop(net: torch.nn.Module, heads: Heads, sample: dict, conditions: list[tuple[str, int, float]],
               T: int, device: torch.device, seed_idx: int = 0) -> dict:
    """All per-t records of one crop. conditions: (kind, severity, param), kind 'none' = clean (first)."""
    assert conditions[0][0] == "none", "clean must come first (it is the reference for the distances)"
    x = sample["image"][None].to(device)                                    # [1, 3, S, S]
    target, valid = sample["target"][None].to(device), sample["valid"][None].to(device)
    content, uid = sample["content"][None].to(device), [int(sample["uid"])]
    w = downsample_valid(valid)
    gt_px = ((target[0] > 0.5) & valid[0]).sum(dim=(1, 2)).cpu().numpy()   # [K]
    present = np.flatnonzero(gt_px > 0)
    small_k = int(present[np.argmin(gt_px[present])])
    dec, cat_head = heads.decoders[seed_idx], heads.categories[seed_idx] if heads.categories else None
    out = {"id": sample["id"], "category": int(sample["category"]), "gt_pixels": gt_px, "small_class": small_k,
           "target": target[0].cpu().numpy().astype(bool), "valid": valid[0].cpu().numpy(), "conditions": {}}
    clean_reps: list[tuple[torch.Tensor, ...]] = []
    for kind, sev, param in conditions:
        if kind == "none":
            xc, occ = x, None
        else:
            xc, occ = degrade(x, content, uid, kind, param)
        rec = {"param": param, "input": denormalize(xc[0]), "prd": [], "drift": [], "dist_clean_t": [],
               "dist_clean_0": [], "pred_map": [], "small_prob": [], "counts": [], "p_true": [], "top1": [],
               "occluded": occ[0].cpu().numpy() if occ is not None else None, "counts_occ": [], "counts_vis": []}
        rep0 = None
        for t, _, reps in iterate_timesteps(net, xc, T):
            reps = tuple(r.clone() for r in reps)
            if kind == "none":
                clean_reps.append(reps)
            if rep0 is None:
                rep0 = reps
            rec["prd"].append(denormalize(net.pcoder1.prd[0]).astype(np.float16))
            rec["drift"].append([float(rel_distance(r, r0)) for r, r0 in zip(reps, rep0)])
            rec["dist_clean_t"].append([float(rel_distance(r, c)) for r, c in zip(reps, clean_reps[t])])
            rec["dist_clean_0"].append([float(rel_distance(r, c)) for r, c in zip(reps, clean_reps[0])])
            z = heads.std(reps)
            logits = dec(z)                                                  # [1, K, S, S]
            prob = torch.sigmoid(logits[0])
            best = prob.max(dim=0)
            rec["pred_map"].append(torch.where(best.values > 0.5, best.indices, NO_CLASS).to(torch.uint8).cpu().numpy())
            rec["small_prob"].append(prob[small_k].cpu().numpy().astype(np.float16))
            rec["counts"].append(pixel_counts(logits, target, valid)[0].cpu().numpy())
            if occ is not None:
                rec["counts_occ"].append(pixel_counts(logits, target, valid & occ)[0].cpu().numpy())
                rec["counts_vis"].append(pixel_counts(logits, target, valid & ~occ)[0].cpu().numpy())
            if cat_head is not None:
                p = torch.softmax(cat_head(z, w), dim=1)[0]
                rec["p_true"].append(float(p[out["category"]]))
                rec["top1"].append(int(p.argmax()))
        for k in ("drift", "dist_clean_t", "dist_clean_0"):
            rec[k] = np.array(rec[k])                                        # [T+1, 5]
            assert rec[k].shape == (T + 1, N_PCODERS)
        for k in ("counts", "counts_occ", "counts_vis"):
            rec[k] = np.array(rec[k]) if rec[k] else None                    # [T+1, K, 3]
        out["conditions"][kind if kind == "none" else f"{kind}_s{sev}"] = rec
    return out
