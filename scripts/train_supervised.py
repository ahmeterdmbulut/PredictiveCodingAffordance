"""Train PVGG16's feedback deconvolutions with the task loss on one split (CLAUDE.md control 6, "supervised").

  python scripts/train_supervised.py --train-run results/train_decoder_iit_aff_<stamp> --device cuda
  python scripts/train_supervised.py --train-run <run> --n-crops 64 --epochs 1 --tag smoke

Decisions (CLAUDE.md control 6, approved 2026-12-06; configs/experiments.json variants.supervised):
init = ImageNet feedback weights; loss of the frozen seed-0 heads at t = 4 on clean train crops
(horizontal flip); SGD lr 1e-3, wd 5e-4 (as target_fb); official sqrt(C); best epoch by clean val task
loss at t = 4 (epoch 0 = ImageNet weights included); <= 10 epochs, patience 5; seed 0.
Output results/train_supervised_<dataset>[_<split kind>][_<tag>]_<timestamp>/:
  weights/pvgg16_imagenet_pretrained_pc{1..5}_pmodule.pth   (--weights-dir for scripts/evaluate_decoder.py)
  log.json, config.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
from scripts.plot_dataset_overlays import git_commit  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.evaluate import load_heads  # noqa: E402
from src.load_predify import DEFAULT_C_SQRT_PATH, build_pvgg16, c_sqrt_values, get_device  # noqa: E402
from src.train_decoder import hflip_batch, make_loader  # noqa: E402
from src.train_feedback import pmodules_of  # noqa: E402
from src.train_supervised import graph_mode, head_of_seed, reps_at, task_loss  # noqa: E402

SPEC = json.loads((ROOT / "configs/experiments.json").read_text())["variants"]["supervised"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run", type=Path, required=True, help="decoder training run (dataset, split, heads)")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=SPEC["max_epochs"])
    p.add_argument("--patience", type=int, default=SPEC["patience"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-crops", type=int, default=None, help="first N train / val crops (smoke runs only)")
    p.add_argument("--log-every", type=int, default=100, help="progress line every N training batches")
    p.add_argument("--tag", default="")
    p.add_argument("--weights-dir", type=Path, default=ROOT / "weights/predify/weights_pvgg16_imagenet")
    p.add_argument("--external-dir", type=Path, default=ROOT / "external")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def gpu_mem(device: torch.device) -> str:
    if device.type != "cuda":
        return ""
    return (f" | GPU max allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
            f"reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB")


def val_loss(net, heads, dec, cat, loader, device, T: int, loss_cfg: dict) -> dict[str, float]:
    """Mean task loss at t = T over the clean val crops (batch means weighted by batch size)."""
    tot, n = {}, 0
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            reps = reps_at(net, x, T)                                          # detached (build_graph False)
            _, parts = task_loss(heads, dec, cat, reps, batch["target"].to(device), batch["valid"].to(device),
                                 batch["category"].to(device), loss_cfg)
            for k, v in parts.items():
                tot[k] = tot.get(k, 0.0) + v * len(x)
            n += len(x)
    return {k: v / n for k, v in tot.items()}


def main() -> None:
    args = parse_args()
    T, seed = SPEC["train_T"], SPEC["seed"]
    train_dir = args.train_run if args.train_run.is_absolute() else ROOT / args.train_run
    tcfg = json.loads((train_dir / "config.json").read_text())
    targs, loss_cfg = tcfg["args"], tcfg["decoder_config"]["loss"]
    kw = {"split_kind": targs["split_kind"]} if targs["dataset"] == "umd" else {}
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)

    sets = {s: build_dataset(targs["dataset"], s, **kw) for s in ("train", "val")}
    if args.n_crops is not None:
        sets = {s: Subset(d, list(range(min(args.n_crops, len(d))))) for s, d in sets.items()}
    train_loader = make_loader(sets["train"], args.batch_size, args.num_workers, shuffle=True, seed=seed)
    val_loader = make_loader(sets["val"], args.batch_size, args.num_workers)
    net = build_pvgg16(weights_dir=args.weights_dir, external_dir=args.external_dir, pcoder_type="PCoderN",
                       hp_set="fixed", device=device, c_sqrt_path=DEFAULT_C_SQRT_PATH)    # official sqrt(C)
    pms = pmodules_of(net)
    pms.requires_grad_(True)
    heads = load_heads(train_dir, tcfg, device)
    dec, cat = head_of_seed(heads, SPEC["head_seed"])
    opt = torch.optim.SGD(pms.parameters(), lr=SPEC["optimizer"]["lr"], weight_decay=SPEC["optimizer"]["weight_decay"])

    kind_tag = f"_{targs['split_kind']}" if targs["dataset"] == "umd" else ""
    name = f"train_supervised_{targs['dataset']}{kind_tag}" + (f"_{args.tag}" if args.tag else "")
    out = args.out_root / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    (out / "weights").mkdir(parents=True)
    print(f"Writing to {out} ({len(sets['train'])} train / {len(sets['val'])} val crops, T = {T}, "
          f"batch {args.batch_size}, category {'yes' if cat is not None else 'no'})", flush=True)

    start = time.perf_counter()
    log = [{"epoch": 0, "val": val_loss(net, heads, dec, cat, val_loader, device, T, loss_cfg),
            "seconds": time.perf_counter() - start}]                                   # ImageNet weights
    best = (log[0]["val"]["total"], 0, copy.deepcopy(pms.state_dict()))
    print(f"epoch 0 (ImageNet feedback): val {log[0]['val']} | {log[0]['seconds']:.0f} s", flush=True)
    bad, stopped = 0, f"max_epochs {args.epochs} reached"
    for epoch in range(1, args.epochs + 1):
        flip_gen = torch.Generator().manual_seed(seed * 1000 + epoch)
        tr, n, t_ep = {}, 0, time.perf_counter()
        for i, batch in enumerate(train_loader, start=1):
            x, target, valid, _ = hflip_batch(batch["image"].to(device), batch["target"].to(device),
                                              batch["valid"].to(device), flip_gen, 0.5)
            with graph_mode(net):
                reps = reps_at(net, x, T)
                loss, parts = task_loss(heads, dec, cat, reps, target, valid, batch["category"].to(device), loss_cfg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
            net.reset()                                                                # drop the graph
            if not math.isfinite(parts["total"]):
                sys.exit(f"non-finite training loss at epoch {epoch}, batch {i}")
            opt.step()
            for k, v in parts.items():
                tr[k] = tr.get(k, 0.0) + v * len(x)
            n += len(x)
            if args.log_every and (i % args.log_every == 0 or i == len(train_loader)):
                el = time.perf_counter() - t_ep
                print(f"  epoch {epoch} batch {i}/{len(train_loader)} | {el:.0f} s | {el / n:.3f} s/image | "
                      f"train total {tr['total'] / n:.4f}{gpu_mem(device)}", flush=True)
        train_s = time.perf_counter() - t_ep
        vl = val_loss(net, heads, dec, cat, val_loader, device, T, loss_cfg)
        log.append({"epoch": epoch, "train": {k: v / n for k, v in tr.items()}, "val": vl, "train_s": train_s,
                    "seconds": time.perf_counter() - start})
        print(f"epoch {epoch}: train {tr['total'] / n:.5f} | val {vl} | train {train_s:.0f} s, total "
              f"{time.perf_counter() - start:.0f} s", flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=2) + "\n")                # progress on disk
        if vl["total"] < best[0]:
            best, bad = (vl["total"], epoch, copy.deepcopy(pms.state_dict())), 0
        else:
            bad += 1
            if bad >= args.patience:
                stopped = f"patience {args.patience} reached at epoch {epoch}"
                break
    pms.load_state_dict(best[2])
    for i, pm in enumerate(pms, start=1):
        torch.save({k: v.cpu() for k, v in pm.state_dict().items()},
                   out / "weights" / f"pvgg16_imagenet_pretrained_pc{i}_pmodule.pth")
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "dataset": targs["dataset"], **kw, "spec": SPEC, "train_T": T, "head_seed": SPEC["head_seed"],
              "loss_cfg": loss_cfg, "has_category": cat is not None, "init": "ImageNet feedback weights",
              "c_sqrt": c_sqrt_values(net), "c_sqrt_file": str(DEFAULT_C_SQRT_PATH),
              "best_epoch": best[1], "best_val_total": best[0], "stopped": stopped,
              "n_train": len(sets["train"]), "n_val": len(sets["val"]), "git_commit": git_commit(),
              "torch": torch.__version__, "platform": platform.platform(),
              "cuda_device": torch.cuda.get_device_name() if device.type == "cuda" else None}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(f"{stopped}; best epoch {best[1]} (val total {best[0]:.5f})")
    print(f"Saved to {out}")
    print("supervised training finished", flush=True)


if __name__ == "__main__":
    main()
