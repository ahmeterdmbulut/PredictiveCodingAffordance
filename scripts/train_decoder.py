"""Train the affordance decoder + category read-out on clean train crops at t = 0, all seeds.

Usage (repo root):
  python scripts/train_decoder.py --dataset iit_aff --device cuda
  python scripts/train_decoder.py --dataset iit_aff --n-train 200 --n-val 64 --max-epochs 1 --seeds 0 --tag smoke
Writes results/train_decoder_<dataset>[_<split_kind>][_<tag>]_<timestamp>/ with config.json,
standardizer.pt, seed<s>/{decoder.pt, category.pt, log.json, val_t0.npz}, metrics.json, timing.json.
Model selection uses val only (never test).
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import build_dataset  # noqa: E402
from src.decoder import AffordanceDecoder, CategoryReadout, count_parameters  # noqa: E402
from src.features import VGG16Features  # noqa: E402
from src.load_predify import get_device  # noqa: E402
from src.metrics import segmentation_scores  # noqa: E402
from src.train_decoder import fit_standardizer, train_one_seed  # noqa: E402

DECODER_CONFIG = ROOT / "configs" / "decoder.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["iit_aff", "umd"], required=True)
    p.add_argument("--split-kind", choices=["category", "novel"], default="category", help="UMD only")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="default: configs/decoder.json")
    p.add_argument("--n-train", type=int, default=None, help="first N train crops (smoke runs only)")
    p.add_argument("--n-val", type=int, default=None, help="first N val crops (smoke runs only)")
    p.add_argument("--max-epochs", type=int, default=None, help="override (smoke runs only)")
    p.add_argument("--batch-size", type=int, default=None, help="override (memory fallback only)")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def git_head(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def first_n(ds, n: int | None):
    return ds if n is None else Subset(ds, list(range(min(n, len(ds)))))


def main() -> None:
    args = parse_args()
    cfg = json.loads(DECODER_CONFIG.read_text())
    for key, val in (("max_epochs", args.max_epochs), ("batch_size", args.batch_size),
                     ("num_workers", args.num_workers)):
        if val is not None:
            cfg[key] = val
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = False

    kw = {"split_kind": args.split_kind} if args.dataset == "umd" else {}
    train_full = build_dataset(args.dataset, "train", **kw)
    val_full = build_dataset(args.dataset, "val", **kw)
    train_ds, val_ds = first_n(train_full, args.n_train), first_n(val_full, args.n_val)
    n_aff = train_full.num_affordances
    n_cat = None if (args.dataset == "umd" and args.split_kind == "novel") else len(train_full.category_names)

    name = "train_decoder_" + args.dataset + (f"_{args.split_kind}" if args.dataset == "umd" else "")
    name += f"_{args.tag}" if args.tag else ""
    out = args.out_root / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)
        (out / "train.log").write_text("\n".join(log_lines) + "\n")

    config = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | {"out_root": "results"},
        "decoder_config": cfg, "decoder_config_file": DECODER_CONFIG.relative_to(ROOT).as_posix(),
        "seeds": seeds, "device": str(device), "n_train": len(train_ds), "n_val": len(val_ds),
        "num_affordances": n_aff, "num_categories": n_cat,
        "affordance_names": list(train_full.affordance_names),
        "category_names": list(train_full.category_names) if n_cat else None,
        "params": {"decoder": count_parameters(AffordanceDecoder(n_aff, cfg["hidden_dim"])),
                   "category": count_parameters(CategoryReadout(n_cat)) if n_cat else None},
        "features": "plain torchvision VGG16 IMAGENET1K_V1 features[3, 8, 15, 22, 29] (== PVGG16 t = 0 reps)",
        "upstream_commits": {n: git_head(ROOT / "external" / n) for n in ("predify", "predify2021")},
        "repo_commit": git_head(ROOT), "torch": torch.__version__, "platform": platform.platform(),
        "cuda_device": torch.cuda.get_device_name() if device.type == "cuda" else None, "cudnn_benchmark": False,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    log(f"Writing to {out.relative_to(ROOT).as_posix()} ({len(train_ds)} train / {len(val_ds)} val crops)")

    features = VGG16Features().to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sc = cfg["standardizer"]
    std, std_idx = fit_standardizer(features, train_ds, sc["n_crops"], sc["seed"], cfg["batch_size"], device,
                                    cfg["num_workers"], sc["std_min"])
    torch.save({"state_dict": std.state_dict(), "train_indices": std_idx}, out / "standardizer.pt")
    timing = {"standardizer_s": time.perf_counter() - t0, "seeds": {}}
    log(f"standardizer fitted on {len(std_idx)} train crops in {timing['standardizer_s']:.0f} s")

    metrics = {"seeds": {}}
    for seed in seeds:
        sd = out / f"seed{seed}"
        sd.mkdir()
        t1 = time.perf_counter()
        res = train_one_seed(cfg, seed, features, std, train_ds, val_ds, n_aff, n_cat, device, log)
        seconds = time.perf_counter() - t1
        (sd / "log.json").write_text(json.dumps({"history": res.history, "stopped": res.stopped,
                                                 "first_epoch_loss_start": res.first_epoch_loss_start,
                                                 "first_epoch_loss_end": res.first_epoch_loss_end}, indent=2) + "\n")
        if res.decoder_state is None:
            log(f"seed {seed}: no valid epoch ({res.stopped}); stopping.")
            break
        torch.save(res.decoder_state, sd / "decoder.pt")
        if res.category_state is not None:
            torch.save(res.category_state, sd / "category.pt")
        np.savez_compressed(sd / "val_t0.npz", counts=res.best_val_counts,
                            cat_logits=res.best_val_cat_logits if res.best_val_cat_logits is not None else np.zeros(0))
        n_imgs = sum(r["train_n"] for r in res.history)
        timing["seeds"][str(seed)] = {
            "seconds": seconds, "epochs": len(res.history),
            "train_s_per_image": sum(r["train_s"] for r in res.history) / max(n_imgs, 1),
            "val_s_per_image": sum(r["val_s"] for r in res.history) / max(len(res.history) * len(val_ds), 1)}
        metrics["seeds"][str(seed)] = {
            "best_decoder_epoch": res.best_decoder_epoch, "best_category_epoch": res.best_category_epoch,
            "val_t0": segmentation_scores(res.best_val_counts, train_full.affordance_names),
            "val_top1_t0": res.best_val_top1 if n_cat else None, "stopped": res.stopped,
            "first_epoch_loss_start": res.first_epoch_loss_start, "first_epoch_loss_end": res.first_epoch_loss_end}
        if device.type == "cuda":
            timing["gpu_memory"] = {"max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                                    "max_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        log(f"seed {seed}: {seconds / 60:.1f} min, train {timing['seeds'][str(seed)]['train_s_per_image'] * 1e3:.1f} "
            f"ms/image, val {timing['seeds'][str(seed)]['val_s_per_image'] * 1e3:.1f} ms/image, "
            f"memory {json.dumps(timing.get('gpu_memory', {}))}")
    log(f"Saved to {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
