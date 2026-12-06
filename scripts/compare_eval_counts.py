"""Compare the counts of two evaluation runs on the same crops (e.g. a refactor vs a reference run).

  python scripts/compare_eval_counts.py --run results/eval_..._clean_main_<new> --ref results/eval_..._speed_bs16_<old>

Criterion (revised 2026-11-30 by the user; the first one, t >= 1 relative difference <= 1e-6, was
stricter than the GPU's own run-to-run reproducibility: two runs of the same code differ by ~1e-4):
  t = 0:  counts and category argmax identical.
  t >= 1: relative count difference (sum |a - b| / sum b) <= 1e-3 per seed and t;
          |mIoU(a) - mIoU(b)| <= 0.01 pp per seed and t (mIoU from counts summed over crops);
          category argmax mismatch <= 0.1 % of all (seed, t >= 1, crop) entries.
If the reference has more crops, its first N crops are used (both runs read the val split in order).
--t0-only (PC variants vs main, CLAUDE.md "Main experiment decisions"): only t = 0 counts and category
argmax must be identical; t >= 1 differences are reported but are the variant's effect, not a failure.
For occlusion runs, also checks counts_occluded + counts_visible == counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import iou_f1, nanmean_last  # noqa: E402

REL_TOL = 1e-3            # relative count difference, t >= 1
MIOU_TOL_PP = 0.01        # |mIoU difference| in pp, t >= 1
ARGMAX_TOL = 1e-3         # fraction of (seed, t >= 1, crop) entries with a different category argmax


def miou_per_seed_t(counts: np.ndarray) -> np.ndarray:
    """counts [S, T+1, N, K, 3] -> mIoU [S, T+1] (sum over crops first)."""
    iou, _ = iou_f1(counts.sum(axis=2))
    return nanmean_last(iou)


def compare(run: Path, ref: Path, t0_only: bool = False) -> dict:
    a, b = np.load(run / "counts.npz"), np.load(ref / "counts.npz")
    n = len(a["ids"])
    assert (a["ids"] == b["ids"][:n]).all(), "different crops"
    ca, cb = a["counts"].astype(np.int64), b["counts"][:, :, :n].astype(np.int64)   # [S, T+1, N, K, 3]
    assert ca.shape == cb.shape, (ca.shape, cb.shape)
    d = np.abs(ca - cb)
    rel = d.sum(axis=(2, 3, 4)) / np.maximum(cb.sum(axis=(2, 3, 4)), 1)             # [S, T+1]
    dmiou = np.abs(miou_per_seed_t(ca) - miou_per_seed_t(cb)) * 100                  # [S, T+1] pp
    out = {"n_crops": n, "t0_identical": bool(d[:, 0].max() == 0),
           "max_abs_diff_per_t": d.max(axis=(0, 2, 3, 4)).tolist(), "rel_diff_max_per_t": rel.max(0).tolist(),
           "miou_abs_diff_pp_max_per_t": dmiou.max(0).tolist()}
    out["rel_ok_t_ge_1"] = bool((rel[:, 1:] <= REL_TOL).all())
    out["miou_ok_t_ge_1"] = bool((dmiou[:, 1:] <= MIOU_TOL_PP).all())
    ok = out["t0_identical"] and (t0_only or (out["rel_ok_t_ge_1"] and out["miou_ok_t_ge_1"]))
    if "cat_logits" in a.files and a["cat_logits"].size:                            # UMD novel: no category
        same = a["cat_logits"].argmax(-1) == b["cat_logits"][:, :, :n].argmax(-1)    # [S, T+1, N]
        out["cat_argmax_t0_identical"] = bool(same[:, 0].all())
        out["cat_argmax_mismatch_t_ge_1"] = {"n": int((~same[:, 1:]).sum()), "of": int(same[:, 1:].size),
                                             "fraction": float((~same[:, 1:]).mean())}
        out["cat_argmax_ok"] = out["cat_argmax_t0_identical"] and (t0_only or out["cat_argmax_mismatch_t_ge_1"]["fraction"] <= ARGMAX_TOL)
        ok = ok and out["cat_argmax_ok"]
    if "counts_occluded" in a.files:
        out["occluded_plus_visible_equal"] = bool(((a["counts_occluded"] + a["counts_visible"]) == a["counts"]).all())
        ok = ok and out["occluded_plus_visible_equal"]
    out["criterion"] = {"t0_only": t0_only, "rel_tol": REL_TOL, "miou_tol_pp": MIOU_TOL_PP, "argmax_tol": ARGMAX_TOL}
    out["pass"] = bool(ok)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--t0-only", action="store_true")
    args = p.parse_args()
    res = compare(*(x if x.is_absolute() else ROOT / x for x in (args.run, args.ref)), t0_only=args.t0_only)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
