"""Diagnostic: Gate 2 (decoder - oracle) mIoU CI under different bootstrap units. Does NOT change Gate 2.

  python scripts/bootstrap_units_gate2.py --eval-run results/eval_iit_aff_val_clean_main_<stamp> \
      --gate2-summary results/gate2_summary_<stamp>

Same inputs as Gate 2 (a): val (IIT-AFF or UMD), clean, t = 0, decoder counts = mean over seeds per crop,
oracle = object-mask counts, mIoU from counts summed over the resampled crops, 10,000 resamples, seed 0.
Rows:
  gate2_rule            unit = image (IIT stem / UMD frame); must reproduce the CI in gate2.json
  proposed              unit = src.analysis.bootstrap_unit (lab session / ImageNet image / UMD tool)
  proposed_stratified   same units, resampled within each group (IIT: imagenet, lab); only if > 1 group
  <group>_only          crops of one group only, proposed units; only if > 1 group
Writes results/gate2_bootstrap_units_<timestamp>/{config.json, bootstrap.json, summary.md}.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import bootstrap_unit, grouped_miou_bootstrap_ci, image_key  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-run", type=Path, required=True)
    p.add_argument("--gate2-summary", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run = args.eval_run if args.eval_run.is_absolute() else ROOT / args.eval_run
    g2_dir = args.gate2_summary if args.gate2_summary.is_absolute() else ROOT / args.gate2_summary
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["condition"] == "clean" and cfg["args"]["split"] == "val"
    d = np.load(run / "counts.npz")
    dec = d["counts"][:, 0].mean(axis=0)                                  # [N, K, 3] seed mean per crop
    om = d["object_mask_counts"].astype(np.float64)                       # [N, K, 3]
    ids, grp = [str(i) for i in d["ids"]], d["groups"]
    img_units = np.array([image_key(i) for i in ids])
    prop_units = np.array([bootstrap_unit(i) for i in ids])

    def ci(sel: np.ndarray, units: np.ndarray, strata: np.ndarray | None = None) -> dict:
        diff, lo, hi = grouped_miou_bootstrap_ci(om[sel], dec[sel], units[sel], args.n_boot, args.seed,
                                                 strata=None if strata is None else strata[sel])
        return {"crops": int(sel.sum()), "units": int(len(set(units[sel].tolist()))),
                "diff_pp": 100 * diff, "ci95_pp": [100 * lo, 100 * hi], "width_pp": 100 * (hi - lo)}

    every = np.ones(len(ids), bool)
    names = {"imagenet": "image", "lab": "session", "umd": "tool"}
    present = sorted(set(grp.tolist()))
    prop_name = " / ".join(names[g] for g in present)
    rows = {"gate2_rule": {"unit": "image" if present != ["umd"] else "frame", **ci(every, img_units)},
            "proposed": {"unit": prop_name, **ci(every, prop_units)}}
    if len(present) > 1:
        rows["proposed_stratified"] = {"unit": f"{prop_name}, within group", **ci(every, prop_units, grp)}
        for g in present:
            rows[f"{g}_only"] = {"unit": names[g], **ci(grp == g, prop_units)}

    ref = json.loads((g2_dir / "gate2.json").read_text())["inputs"]["bootstrap"]
    got = rows["gate2_rule"]
    assert abs(got["diff_pp"] - 100 * ref["diff"]) < 1e-9 and np.allclose(got["ci95_pp"], [100 * x for x in ref["ci95"]]), \
        "image-level bootstrap does not reproduce gate2.json"

    stamp = datetime.now()
    out = args.out_root / f"gate2_bootstrap_units_{stamp:%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    (out / "bootstrap.json").write_text(json.dumps(rows, indent=1) + "\n")
    (out / "config.json").write_text(json.dumps(
        {"eval_run": run.relative_to(ROOT).as_posix(), "gate2_summary": g2_dir.relative_to(ROOT).as_posix(),
         "n_boot": args.n_boot, "seed": args.seed, "t": 0, "split": "val", "condition": "clean",
         "statistic": "mIoU(decoder, seed-mean counts per crop) - mIoU(object-mask oracle), percentile CI",
         "note": "diagnostic only; Gate 2 rule (image units) unchanged"}, indent=2) + "\n")
    lines = [f"# Gate 2 (a) difference under different bootstrap units ({stamp:%Y-%m-%d})", "",
             "Diagnostic only; the Gate 2 rule (image units) is unchanged. Decoder - oracle mIoU, pp, "
             f"{cfg['args']['train_run']} -> val, clean, t = 0, {args.n_boot} resamples, seed {args.seed}.", "",
             "| row | unit | crops | units | diff | 95 % CI | width |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {r['unit']} | {r['crops']} | {r['units']} | {r['diff_pp']:+.2f} | "
              f"[{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] | {r['width_pp']:.2f} |" for k, r in rows.items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Saved to {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
