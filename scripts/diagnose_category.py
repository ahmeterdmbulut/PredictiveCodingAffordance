"""Descriptive val diagnostic: why category top-1 does not rise under Predify-style dynamics.

  python scripts/diagnose_category.py --train-run results/train_decoder_iit_aff_<stamp> --device cuda
  python scripts/diagnose_category.py --train-run <run> --n-crops 8 --T 2 --device cpu --tag smoke

Val only (refuses test). Every batch runs the clean and the degraded crops together through PVGG16
(fixed + PCoderN, t = 0..T; Predify dynamics are per image, so pairing changes nothing but speed).
Per crop and t it keeps (src/category_diagnostics.py):
- full-map distance per PCoder: degraded(t) vs clean(t), degraded(t) vs clean(0), clean(t) vs clean(0);
- the read-out input (pooled standardized pc1..pc5, [1472]) of both passes; from it, per seed, top-1 per t,
  layer swaps t = 0 <-> T, "repair" swaps (one layer of degraded t = 0 replaced by clean t = 0), and the
  per-layer contribution to the centred true-class logit.
Writes results/diag_category_<dataset>_val_<condition>[_<tag>]_<stamp>/ (config.json, summary.json,
features.npz). Nothing here changes the main analysis, its read-outs or its labels.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_decoder import FROZEN_DEGRADATIONS, severity_value  # noqa: E402
from src.category_diagnostics import (layer_distance, pooled_features, swap_table,  # noqa: E402
                                      true_class_contributions)
from src.datasets import build_dataset  # noqa: E402
from src.degrade import KINDS, degrade  # noqa: E402
from src.evaluate import load_heads  # noqa: E402
from src.load_predify import N_PCODERS, build_pvgg16, get_device, iterate_timesteps  # noqa: E402
from src.pc_dynamics import rel_distance  # noqa: E402
from src.train_decoder import make_loader  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run", type=Path, required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--degradation", choices=KINDS, default="gaussian_noise")
    p.add_argument("--severity", type=int, choices=[1, 2, 3, 4], default=2)
    p.add_argument("--pairs-per-batch", type=int, default=8, help="clean + degraded -> 2x crops per pass")
    p.add_argument("--n-crops", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--tag", default="")
    p.add_argument("--weights-dir", type=Path, default=ROOT / "weights/predify/weights_pvgg16_imagenet")
    p.add_argument("--external-dir", type=Path, default=ROOT / "external")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


@torch.no_grad()
def collect(net, heads, loader, T, device, kind, param) -> dict:
    """One paired pass over the loader -> arrays (see module docstring)."""
    n = len(loader.dataset)
    map_dist = np.zeros((3, T + 1, n, N_PCODERS), np.float32)      # deg-clean(t), deg-clean(0), clean(t)-clean(0)
    pooled = np.zeros((2, T + 1, n, 1472), np.float32)              # [clean, degraded]
    labels, groups, row, start = np.zeros(n, np.int64), [], 0, time.perf_counter()
    for i, batch in enumerate(loader, start=1):
        x, valid = batch["image"].to(device), batch["valid"].to(device)
        b = len(x)
        xd, _ = degrade(x, batch["content"].to(device), batch["uid"].tolist(), kind, param)
        both, v2 = torch.cat([x, xd]), torch.cat([valid, valid])   # [2b, 3, S, S], [2b, S, S]
        clean0 = None
        for t, _, reps in iterate_timesteps(net, both, T):
            cl, dg = tuple(r[:b] for r in reps), tuple(r[b:] for r in reps)
            if t == 0:
                clean0 = tuple(r.clone() for r in cl)
            for j, (rc, rd, r0) in enumerate(zip(cl, dg, clean0)):
                map_dist[0, t, row:row + b, j] = rel_distance(rd, rc).cpu().numpy()
                map_dist[1, t, row:row + b, j] = rel_distance(rd, r0).cpu().numpy()
                map_dist[2, t, row:row + b, j] = rel_distance(rc, r0).cpu().numpy()
            p = pooled_features(heads.std(reps), v2).cpu().numpy()  # [2b, 1472]
            pooled[0, t, row:row + b], pooled[1, t, row:row + b] = p[:b], p[b:]
        labels[row:row + b] = batch["category"].numpy()
        groups += list(batch["group"])
        row += b
        if i % 20 == 0 or row == n:
            el = time.perf_counter() - start
            print(f"batch {i}/{len(loader)} | {row}/{n} crops | {el:.0f} s | {el / row:.3f} s/pair", flush=True)
    return {"map_dist": map_dist, "pooled": pooled, "labels": labels, "groups": np.array(groups),
            "seconds": time.perf_counter() - start}


def summarize(d: dict, heads, T: int) -> dict:
    """Per seed: top-1 curves, swaps, contributions; distances (seed-independent)."""
    pc, pd, y = d["pooled"][0], d["pooled"][1], d["labels"]
    out = {"n_crops": int(len(y)), "layers": [f"pc{l}" for l in range(1, N_PCODERS + 1)],
           "map_distance_mean": {k: d["map_dist"][i].mean(1).tolist() for i, k in
                                 enumerate(("deg_vs_clean_t", "deg_vs_clean_0", "clean_t_vs_clean_0"))},
           "pooled_distance_mean": {
               "deg_vs_clean_t": np.stack([layer_distance(pd[t], pc[t]).mean(0) for t in range(T + 1)]).tolist(),
               "deg_vs_clean_0": np.stack([layer_distance(pd[t], pc[0]).mean(0) for t in range(T + 1)]).tolist(),
               "clean_t_vs_clean_0": np.stack([layer_distance(pc[t], pc[0]).mean(0) for t in range(T + 1)]).tolist()},
           "seeds": {}}
    for seed, head in zip(heads.seeds, heads.categories):
        W, b = head.linear.weight.detach().cpu().numpy(), head.linear.bias.detach().cpu().numpy()
        top1 = lambda p: float(((p @ W.T + b).argmax(1) == y).mean())  # noqa: E731
        contrib = {k: true_class_contributions(W, b, p, y).mean(0).tolist() for k, p in
                   (("clean_t0", pc[0]), (f"clean_t{T}", pc[T]), ("deg_t0", pd[0]), (f"deg_t{T}", pd[T]))}
        out["seeds"][str(seed)] = {
            "top1_clean": [top1(pc[t]) for t in range(T + 1)],
            "top1_deg": [top1(pd[t]) for t in range(T + 1)],
            "swap_deg_t0_tT": swap_table(W, b, pd[0], pd[T], y),          # which layer's change moves top-1
            "swap_clean_t0_tT": swap_table(W, b, pc[0], pc[T], y),
            "repair_deg_t0_with_clean_t0": swap_table(W, b, pd[0], pc[0], y),  # which layer's damage matters
            "contribution_true_centred_mean": contrib,
            "contribution_columns": [*out["layers"], "bias"]}
    return out


def main() -> None:
    args = parse_args()
    train_dir = args.train_run if args.train_run.is_absolute() else ROOT / args.train_run
    tcfg = json.loads((train_dir / "config.json").read_text())
    targs = tcfg["args"]
    if not tcfg["num_categories"]:
        sys.exit("This run has no category read-out.")
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    kw = {"split_kind": targs["split_kind"]} if targs["dataset"] == "umd" else {}
    ds = build_dataset(targs["dataset"], "val", **kw)                 # val only
    sub = ds if args.n_crops is None else Subset(ds, list(range(min(args.n_crops, len(ds)))))
    loader = make_loader(sub, args.pairs_per_batch, args.num_workers)
    net = build_pvgg16(weights_dir=args.weights_dir, external_dir=args.external_dir,
                       pcoder_type="PCoderN", hp_set="fixed", device=device)
    heads = load_heads(train_dir, tcfg, device)
    param = severity_value(FROZEN_DEGRADATIONS, targs["dataset"], args.degradation, args.severity)
    condition = f"{args.degradation}_s{args.severity}"
    kind_tag = f"_{targs['split_kind']}" if targs["dataset"] == "umd" else ""
    name = f"diag_category_{targs['dataset']}{kind_tag}_val_{condition}" + (f"_{args.tag}" if args.tag else "")
    out = args.out_root / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "train_run": train_dir.relative_to(ROOT).as_posix(), "split": "val", "n_crops": len(sub),
              "degradation": {"kind": args.degradation, "severity": args.severity, "param": param},
              "pc_variant": "main (fixed + PCoderN)", "purpose": "descriptive diagnostic, not part of the main analysis",
              "torch": torch.__version__, "platform": platform.platform(),
              "cuda_device": torch.cuda.get_device_name() if device.type == "cuda" else None}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Writing to {out} ({len(sub)} crop pairs, T = {args.T})", flush=True)
    d = collect(net, heads, loader, args.T, device, args.degradation, param)
    T = args.T
    np.savez_compressed(out / "features.npz", map_dist=d["map_dist"], labels=d["labels"], groups=d["groups"],
                        pooled_t0=d["pooled"][:, 0], pooled_tT=d["pooled"][:, T])
    summary = summarize(d, heads, T) | {"seconds": d["seconds"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for seed, s in summary["seeds"].items():
        print(f"seed {seed}: top-1 clean {s['top1_clean'][0]:.4f} -> {s['top1_clean'][T]:.4f} | "
              f"degraded {s['top1_deg'][0]:.4f} -> {s['top1_deg'][T]:.4f}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
