"""Object-mask oracle baseline on one dataset split (labels only, no model).

Usage (repo root):
  python scripts/run_object_mask_baseline.py --dataset iit_aff --split val
Writes results/objmask_<dataset>[_<split_kind>]_<split>_<timestamp>/ with config.json,
metrics.json and counts.npz (counts [N, K, 3], ids, groups, gt_pixels [N, K]).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines import object_mask_counts  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.metrics import segmentation_scores  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["iit_aff", "umd"], required=True)
    p.add_argument("--split", choices=["train", "val", "test"], required=True)
    p.add_argument("--split-kind", choices=["category", "novel"], default="category", help="UMD only")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    kw = {"split_kind": args.split_kind} if args.dataset == "umd" else {}
    ds = build_dataset(args.dataset, args.split, **kw)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=args.num_workers)
    counts, gt_px, groups = [], [], []
    for batch in loader:
        valid = batch["valid"]                                        # [B, S, S]
        counts.append(object_mask_counts(batch["target"], valid))     # [B, K, 3]
        gt_px.append(((batch["target"] > 0.5) & valid[:, None]).sum(dim=(2, 3)))
        groups += list(batch["group"])
    counts_np = torch.cat(counts).numpy()
    gt_np = torch.cat(gt_px).numpy()
    n_aff = (gt_np > 0).sum(axis=1)                                   # affordances per crop

    tag = f"{args.dataset}_{args.split_kind}" if args.dataset == "umd" else args.dataset
    out = args.out_root / f"objmask_{tag}_{args.split}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    scores = segmentation_scores(counts_np, ds.affordance_names)
    metrics = {"n_crops": len(ds), "n_single_affordance_crops": int((n_aff == 1).sum()),
               "n_crops_without_labels": int((n_aff == 0).sum()), **scores}
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "out_root": "results",
              "definition": "silhouette = valid & any affordance; every affordance present in the crop is "
                            "predicted over the whole silhouette (TP = part, FP = silhouette - part, FN = 0)"}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(out / "counts.npz", counts=counts_np, gt_pixels=gt_np,
                        ids=np.array(ds.ids), groups=np.array(groups))
    print(f"{tag} {args.split}: {len(ds)} crops, {metrics['n_single_affordance_crops']} single-affordance")
    print(f"oracle mIoU {scores['miou']:.3f}")
    for name, v in sorted(scores["iou"].items(), key=lambda kv: -(kv[1] or -1)):
        print(f"  {name:8s} IoU {v:.3f}" if v is not None else f"  {name:8s} absent")
    print(f"Saved to {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
