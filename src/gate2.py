"""Gate 2 pass rule (CLAUDE.md "Gates", fixed 2026-11-29 before any decoder result).

IIT-AFF val, clean, fixed + PCoderN, 3 seeds, threshold 0.5, mIoU excluding background.
(a) mean_s mIoU_s(0) > oracle mIoU AND grouped paired bootstrap 95 % CI of
    (seed-mean decoder - oracle) mIoU has lower bound > 0.
(b) std_s (ddof 1) of mIoU(0) <= 1.0 pp and of top-1(0) <= 1.0 pp.
(c) reported, not deciding: |mean mIoU(T) - mean mIoU(0)| <= 2.0 pp, every seed <= 3.0 pp,
    |mean top-1(T) - mean top-1(0)| <= 2.0 pp.
Decision = (a) and (b). Inputs are fractions; the rule works in percentage points.
UMD gets the same numbers reported (not deciding). Without a category read-out (UMD novel split)
top-1 is None and (b), (c) use mIoU only.
"""
from __future__ import annotations

import numpy as np

from src.analysis import grouped_miou_bootstrap_ci, image_key
from src.metrics import iou_f1, nanmean_last, top1_correct

SEED_STD_MAX_PP = 1.0
CLEAN_MEAN_MAX_PP = 2.0
CLEAN_SEED_MAX_PP = 3.0
CLEAN_TOP1_MAX_PP = 2.0


def gate2_inputs(counts: np.ndarray, cat_logits: np.ndarray | None, category: np.ndarray,
                 oracle_counts: np.ndarray, ids: np.ndarray, T: int,
                 n_boot: int = 10_000, seed: int = 0) -> dict:
    """counts [S, T+1, N, K, 3], cat_logits [S, T+1, N, C] (None: no category read-out), category [N],
    oracle_counts [N, K, 3], ids [N] -> the numbers the rule needs (fractions)."""
    iou, _ = iou_f1(counts.sum(axis=2))                                  # [S, T+1, K]
    miou = nanmean_last(iou)                                             # [S, T+1]
    top1 = None if cat_logits is None else top1_correct(cat_logits, category).mean(axis=-1)   # [S, T+1]
    groups = np.array([image_key(str(i)) for i in ids])
    diff, lo, hi = grouped_miou_bootstrap_ci(oracle_counts.astype(np.float64), counts[:, 0].mean(axis=0),
                                             groups, n_boot, seed)
    oracle_iou, _ = iou_f1(oracle_counts.sum(axis=0))
    return {"T": T, "miou_t0": miou[:, 0].tolist(), "miou_tT": miou[:, T].tolist(),
            "top1_t0": None if top1 is None else top1[:, 0].tolist(),
            "top1_tT": None if top1 is None else top1[:, T].tolist(),
            "oracle_miou": float(nanmean_last(oracle_iou)),
            "bootstrap": {"diff": diff, "ci95": [lo, hi], "n_boot": n_boot, "seed": seed,
                          "n_groups": int(len(set(groups.tolist()))), "unit": "image (stem)",
                          "decoder_counts": "mean over seeds per crop"}}


def check_pass_rule(inp: dict) -> dict:
    """Apply the Gate 2 rule to gate2_inputs(...) output."""
    pp = lambda v: 100 * np.asarray(v, dtype=np.float64)                 # noqa: E731
    m0, mT = pp(inp["miou_t0"]), pp(inp["miou_tT"])
    oracle = 100 * inp["oracle_miou"]
    lo = 100 * inp["bootstrap"]["ci95"][0]
    std_m = float(np.std(m0, ddof=1))
    d_mean, d_seed = float(mT.mean() - m0.mean()), (mT - m0)
    has_top1 = inp["top1_t0"] is not None                                # False: no category read-out
    if has_top1:
        a0, aT = pp(inp["top1_t0"]), pp(inp["top1_tT"])
        std_a, d_top1 = float(np.std(a0, ddof=1)), float(aT.mean() - a0.mean())
    rules = {
        "a": {"pass": bool(m0.mean() > oracle and lo > 0),
              "detail": {"mean_miou_t0": round(float(m0.mean()), 2), "oracle_miou": round(oracle, 2),
                         "diff": round(100 * inp["bootstrap"]["diff"], 2), "ci95_low": round(lo, 2),
                         "ci95_high": round(100 * inp["bootstrap"]["ci95"][1], 2)},
              "text": "mean mIoU(0) > oracle mIoU and grouped bootstrap CI lower bound of (decoder - oracle) > 0"},
        "b": {"pass": bool(std_m <= SEED_STD_MAX_PP and (not has_top1 or std_a <= SEED_STD_MAX_PP)),
              "detail": {"std_miou_t0": round(std_m, 3), "std_top1_t0": round(std_a, 3) if has_top1 else "n/a",
                         "max": SEED_STD_MAX_PP},
              "text": "std over seeds (ddof 1) of mIoU(0) and top-1(0) <= 1.0 pp"},
        "c": {"pass": bool(abs(d_mean) <= CLEAN_MEAN_MAX_PP and np.all(np.abs(d_seed) <= CLEAN_SEED_MAX_PP)
                           and (not has_top1 or abs(d_top1) <= CLEAN_TOP1_MAX_PP)),
              "detail": {"miou_mean_change": round(d_mean, 2), "miou_seed_changes": [round(float(x), 2) for x in d_seed],
                         "top1_mean_change": round(d_top1, 2) if has_top1 else "n/a", "T": inp["T"]},
              "text": f"clean |mIoU(T) - mIoU(0)| <= 2.0 pp (mean), <= 3.0 pp (each seed); |top-1 change| <= 2.0 pp",
              "decides": False},
    }
    return {"rules": rules, "pass": bool(rules["a"]["pass"] and rules["b"]["pass"]),
            "decision_rules": ["a", "b"], "c_failed_needs_report": not rules["c"]["pass"]}
