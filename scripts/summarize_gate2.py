"""Apply the Gate 2 rule to an evaluation run (IIT-AFF val, clean, fixed + PCoderN) and write a summary.

Usage (repo root):
  python scripts/summarize_gate2.py --eval-run results/eval_iit_aff_val_clean_main_<stamp> --objmask-run results/objmask_iit_aff_val_<stamp>
Everything is recomputed from counts.npz (no model). The oracle counts stored with the evaluation
are checked against the separate object-mask run. Writes results/gate2_summary_<stamp>/{gate2.json, summary.md}.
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
from src.datasets import IIT_AFFORDANCES  # noqa: E402
from src.gate2 import check_pass_rule, gate2_inputs  # noqa: E402
from src.metrics import iou_f1, nanmean_last  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-run", type=Path, required=True)
    p.add_argument("--objmask-run", type=Path, required=True)
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def rel(p: Path) -> str:
    return (p if p.is_absolute() else ROOT / p).resolve().relative_to(ROOT).as_posix()


def fmt(x: float) -> str:
    return f"{100 * x:.2f}"


def main() -> None:
    args = parse_args()
    ev = ROOT / rel(args.eval_run)
    om_dir = ROOT / rel(args.objmask_run)
    ecfg = json.loads((ev / "config.json").read_text())
    emet = json.loads((ev / "metrics.json").read_text())
    d = np.load(ev / "counts.npz")
    om = np.load(om_dir / "counts.npz")
    assert ecfg["condition"] == "clean" and ecfg["args"]["split"] == "val", "Gate 2 uses clean IIT-AFF val"
    assert np.array_equal(om["ids"], d["ids"]), "object-mask run and evaluation cover different crops"
    assert np.array_equal(om["counts"], d["object_mask_counts"]), "oracle counts differ between runs"
    T = ecfg["T"]
    names = IIT_AFFORDANCES
    seeds = emet["seeds"]

    inp = gate2_inputs(d["counts"], d["cat_logits"], d["category"], d["object_mask_counts"], d["ids"], T)
    rule = check_pass_rule(inp)
    iou, f1 = iou_f1(d["counts"].sum(axis=2))                        # [S, T+1, K]
    iou_sil, _ = iou_f1(d["counts_sil"].sum(axis=2))
    oracle_iou, _ = iou_f1(d["object_mask_counts"].sum(axis=0))
    miou, miou_sil = nanmean_last(iou), nanmean_last(iou_sil)        # [S, T+1]
    top1 = np.array(emet["top1"])

    out = args.out_root / f"gate2_summary_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    record = {"eval_run": rel(ev), "objmask_run": rel(om_dir), "train_run": ecfg["args"]["train_run"],
              "inputs": inp, "rule": rule,
              "diagnostics": {"miou_silhouette_t0": miou_sil[:, 0].tolist(),
                              "t0_consistency": emet.get("t0_consistency")}}
    (out / "gate2.json").write_text(json.dumps(record, indent=2) + "\n")

    L = [f"# Gate 2 summary ({datetime.now():%Y-%m-%d})", "",
         f"Evaluation `{rel(ev)}`, training `{ecfg['args']['train_run']}`, oracle `{rel(om_dir)}`.",
         f"IIT-AFF val, clean, fixed + PCoderN, seeds {seeds}, {emet['n_crops']} crops, threshold 0.5, t = 0..{T}.", "",
         f"**Gate 2: {'PASS' if rule['pass'] else 'FAIL'}** (decided by (a) and (b); (c) is reported only).", "",
         "| rule | pass | detail |", "|---|---|---|"]
    for k, r in rule["rules"].items():
        text = r["text"].replace("|", "\\|")
        L.append(f"| ({k}) {text}{'' if r.get('decides', True) else ' [not deciding]'} | "
                 f"{'PASS' if r['pass'] else 'FAIL'} | `{json.dumps(r['detail'])}` |")
    tc = emet.get("t0_consistency")
    if tc:
        L += ["", f"t = 0 consistency (PVGG16 t = 0 vs plain VGG16 at training): {'PASS' if tc['pass'] else 'FAIL'} "
              f"(`{json.dumps({k: v for k, v in tc.items() if k != 'pass'})}`)"]
    L += ["", "## mIoU (%) at t = 0", "", "| | " + " | ".join(f"seed {s}" for s in seeds) + " | mean |",
          "|---|" + "---|" * (len(seeds) + 1),
          "| decoder | " + " | ".join(fmt(v) for v in miou[:, 0]) + f" | {fmt(miou[:, 0].mean())} |",
          "| decoder restricted to oracle silhouette (diagnostic) | " + " | ".join(fmt(v) for v in miou_sil[:, 0])
          + f" | {fmt(miou_sil[:, 0].mean())} |",
          f"| object-mask oracle | | | | {fmt(inp['oracle_miou'])} |", "",
          f"Bootstrap (seed-mean decoder - oracle), {inp['bootstrap']['n_groups']} images resampled: "
          f"{fmt(inp['bootstrap']['diff'])} pp, 95 % CI [{fmt(inp['bootstrap']['ci95'][0])}, {fmt(inp['bootstrap']['ci95'][1])}].",
          "", "## Per-class IoU (%) at t = 0", "",
          "| affordance | decoder mean | seed std | restricted to silhouette | oracle | decoder F1 mean |", "|---|---|---|---|---|---|"]
    for k, n in enumerate(names):
        L.append(f"| {n} | {fmt(iou[:, 0, k].mean())} | {100 * iou[:, 0, k].std(ddof=1):.2f} | "
                 f"{fmt(iou_sil[:, 0, k].mean())} | {fmt(oracle_iou[k])} | {fmt(f1[:, 0, k].mean())} |")
    L += ["", "## Clean curves over t (seed mean, %)", "", "| t | " + " | ".join(str(t) for t in range(T + 1)) + " |",
          "|---|" + "---|" * (T + 1),
          "| mIoU | " + " | ".join(fmt(v) for v in miou.mean(0)) + " |",
          "| mIoU silhouette | " + " | ".join(fmt(v) for v in miou_sil.mean(0)) + " |",
          "| top-1 | " + " | ".join(fmt(v) for v in top1.mean(0)) + " |", "", "## Groups (seed mean, %)", "",
          f"| group | crops | mIoU t=0 | mIoU t={T} | oracle | top-1 t=0 | top-1 t={T} |", "|---|---|---|---|---|---|---|"]
    for g, gm in emet["groups"].items():
        gmi, gt1 = np.array(gm["miou"]), np.array(gm["top1"])
        L.append(f"| {g} | {gm['n_crops']} | {fmt(gmi[:, 0].mean())} | {fmt(gmi[:, T].mean())} | "
                 f"{fmt(gm['oracle_miou'])} | {fmt(gt1[:, 0].mean())} | {fmt(gt1[:, T].mean())} |")
    drift_path = ev / "drift_summary.json"
    if drift_path.exists():
        ds = json.loads(drift_path.read_text())
        L += ["", f"## Clean feature drift (mean over {ds['n_crops']} crops)", "",
              "| PCoder | " + " | ".join(f"t={t}" for t in range(T + 1)) + " |", "|---|" + "---|" * (T + 1)]
        for k in range(1, 6):
            L.append(f"| pc{k} | " + " | ".join(f"{v:.3f}" for v in ds[f"pcoder{k}"]["mean"]) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:16]))
    print(f"Saved to {rel(out)}")


if __name__ == "__main__":
    main()
