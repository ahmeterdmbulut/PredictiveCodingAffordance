"""Break the Gate 2 val numbers down by group (ImageNet photos vs lab frames). Descriptive only.

  python scripts/analyze_gate2_groups.py --eval-run results/eval_iit_aff_val_clean_main_<stamp>

Reads only counts.npz of an evaluation run (val, clean); no model, no test split. t = 0 unless --t.
Decoder numbers = mean over seeds of the per-seed score (as in the Gate 2 summary); every score is
computed from counts summed over the crops of a cell, never per crop.
Writes results/gate2_groups_<timestamp>/{config.json, groups.json, summary.md} with:
  A. group x affordance: crops with it, median part share of the silhouette (all labelled pixels in the crop), IoU decoder / restricted to
     silhouette / oracle
  B. group x (single- vs multi-affordance crops): mIoU decoder / restricted / oracle
  C. group x object category: crops, decoder mIoU, oracle mIoU, category top-1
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
from src.datasets import build_dataset  # noqa: E402
from src.metrics import FP, TP, iou_f1, nanmean_last  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-run", type=Path, required=True)
    p.add_argument("--t", type=int, default=0)
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def seed_mean_iou(counts: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """counts [S, N, K, 3], sel [N] bool -> per-class IoU [K], mean over seeds of the per-seed IoU."""
    iou, _ = iou_f1(counts[:, sel].sum(axis=1))                         # [S, K]
    return iou.mean(axis=0)


def seed_mean_miou(counts: np.ndarray, sel: np.ndarray, present: np.ndarray | None = None) -> float:
    """counts [S, N, K, 3] -> mean over seeds of mIoU. present [K] bool: average only over these
    classes (classes with ground truth in the cell), so a class that is absent in the cell but
    predicted in a few pixels does not count as IoU 0 (the oracle never predicts absent classes)."""
    iou, _ = iou_f1(counts[:, sel].sum(axis=1))                         # [S, K]
    if present is not None:
        iou = iou[:, present]
    return float(nanmean_last(iou).mean())


def oracle_miou(om: np.ndarray, sel: np.ndarray, present: np.ndarray) -> float:
    return float(nanmean_last(oracle_iou(om, sel)[present]))


def oracle_iou(om: np.ndarray, sel: np.ndarray) -> np.ndarray:
    return iou_f1(om[sel].sum(axis=0))[0]                               # [K]


def part_share(om: np.ndarray) -> np.ndarray:
    """Oracle counts [N, K, 3] -> part / silhouette per crop and class [N, K] (NaN where absent).
    For a present class the oracle predicts the silhouette, so TP = part and TP + FP = silhouette."""
    tp, fp = om[..., TP].astype(float), om[..., FP].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tp > 0, tp / (tp + fp), np.nan)


def pct(x: float | None) -> str:
    return "-" if x is None or np.isnan(x) else f"{100 * x:.1f}"


def main() -> None:
    args = parse_args()
    run = args.eval_run if args.eval_run.is_absolute() else ROOT / args.eval_run
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["condition"] == "clean" and cfg["args"]["split"] == "val", "val, clean only"
    d = np.load(run / "counts.npz")
    t = args.t
    dec, sil, om = d["counts"][:, t], d["counts_sil"][:, t], d["object_mask_counts"]   # [S, N, K, 3], [N, K, 3]
    groups, gt_px, cat = d["groups"], d["gt_pixels"], d["category"]
    top1 = (d["cat_logits"][:, t].argmax(-1) == cat).mean(0)            # [N] fraction of seeds correct
    ds = build_dataset("iit_aff", "val")
    assert list(d["ids"]) == ds.ids
    names, cat_names = ds.affordance_names, ds.category_names
    n_aff = (gt_px > 0).sum(1)
    share = part_share(om)

    # Consistency with the evaluation's own group numbers (metrics.json).
    m = json.loads((run / "metrics.json").read_text())
    for g in ("imagenet", "lab"):
        sel = groups == g
        assert abs(seed_mean_miou(dec, sel) - np.mean([r[t] for r in m["groups"][g]["miou"]])) < 1e-9
        assert abs(float(nanmean_last(oracle_iou(om, sel))) - m["groups"][g]["oracle_miou"]) < 1e-9

    out = {"t": t, "A_group_affordance": {}, "B_single_multi": {}, "C_group_category": {}}
    for g in ("imagenet", "lab"):
        gs = groups == g
        iou_d, iou_s, iou_o = seed_mean_iou(dec, gs), seed_mean_iou(sil, gs), oracle_iou(om, gs)
        out["A_group_affordance"][g] = {
            n: {"crops_with": int((gt_px[gs, k] > 0).sum()),
                "median_part_share_of_object": None if np.all(np.isnan(share[gs, k])) else float(np.nanmedian(share[gs, k])),
                "iou_decoder": float(iou_d[k]), "iou_restricted": float(iou_s[k]), "iou_oracle": float(iou_o[k])}
            for k, n in enumerate(names)}
        for kind, sel in (("single", gs & (n_aff == 1)), ("multi", gs & (n_aff > 1))):
            present = gt_px[sel].sum(0) > 0
            out["B_single_multi"][f"{g}/{kind}"] = {
                "crops": int(sel.sum()), "n_affordances": int(present.sum()),
                "miou_decoder": seed_mean_miou(dec, sel, present), "miou_restricted": seed_mean_miou(sil, sel, present),
                "miou_oracle": oracle_miou(om, sel, present)}
        for c, cn in enumerate(cat_names):
            sel = gs & (cat == c)
            if sel.any():
                present = gt_px[sel].sum(0) > 0
                out["C_group_category"][f"{g}/{cn}"] = {
                    "crops": int(sel.sum()), "affordances": [n for n, p in zip(names, present) if p],
                    "miou_decoder": seed_mean_miou(dec, sel, present), "miou_oracle": oracle_miou(om, sel, present),
                    "top1": float(top1[sel].mean())}

    stamp = datetime.now()
    dst = args.out_root / f"gate2_groups_{stamp:%Y%m%d-%H%M%S}"
    dst.mkdir(parents=True)
    (dst / "groups.json").write_text(json.dumps(out, indent=1) + "\n")
    (dst / "config.json").write_text(json.dumps(
        {"eval_run": run.relative_to(ROOT).as_posix(), "t": t, "split": "val", "condition": "clean",
         "decoder": "mean over seeds of the per-seed score; counts summed over crops of each cell",
         "part_share": "part pixels / silhouette pixels per crop (silhouette = all labelled pixels in the crop, incl. neighbouring objects; from oracle counts), median over crops with the class"},
        indent=2) + "\n")

    lines = [f"# Gate 2 val numbers by group ({stamp:%Y-%m-%d})", "",
             f"From `{run.relative_to(ROOT).as_posix()}/counts.npz`, t = {t}, clean val. Descriptive only "
             "(Gate 2 is decided on the whole val split). Numbers in %.", "",
             "## A. Affordance x group: IoU decoder / restricted to silhouette / oracle", "",
             "| affordance | group | crops with it | median part share of silhouette | decoder | restricted | oracle |",
             "|---|---|---|---|---|---|---|"]
    for k, n in enumerate(names):
        for g in ("imagenet", "lab"):
            r = out["A_group_affordance"][g][n]
            lines.append(f"| {n} | {g} | {r['crops_with']} | {pct(r['median_part_share_of_object'])} | "
                         f"{pct(r['iou_decoder'])} | {pct(r['iou_restricted'])} | {pct(r['iou_oracle'])} |")
    lines += ["", "## B. Single- vs multi-affordance crops: mIoU over the affordances present in the cell", "",
              "| group / crops | crops | affordances | decoder | restricted | oracle |", "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {r['crops']} | {r['n_affordances']} | {pct(r['miou_decoder'])} | {pct(r['miou_restricted'])} | "
              f"{pct(r['miou_oracle'])} |" for k, r in out["B_single_multi"].items()]
    lines += ["", "## C. Object category x group: mIoU over the affordances present in the cell", "",
              "| group / category | crops | affordances present | decoder mIoU | oracle mIoU | category top-1 |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {r['crops']} | {', '.join(r['affordances'])} | {pct(r['miou_decoder'])} | "
              f"{pct(r['miou_oracle'])} | {pct(r['top1'])} |" for k, r in out["C_group_category"].items()]
    (dst / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Saved to {dst.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
