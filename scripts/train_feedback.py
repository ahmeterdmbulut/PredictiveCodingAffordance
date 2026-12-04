"""Fine-tune PVGG16's feedback deconvolutions on one target split (CLAUDE.md control 7, "target_fb").

  python scripts/train_feedback.py --train-run results/train_decoder_iit_aff_<stamp> --device cuda
  python scripts/train_feedback.py --train-run <run> --n-crops 64 --epochs 2 --tag smoke

Starts from the ImageNet feedback weights; Predify's reconstruction loss (src/train_feedback.py) on clean
train crops (horizontal flip), seed 0; best epoch by summed val loss, patience 5 (configs/experiments.json).
Then sqrt(C) is recomputed for the new weights with the official procedure (src.c_sqrt_calibration.calibrate:
CPU, cuDNN off, seed 0) on 16 seeded train crops of the split.
Output results/train_feedback_<dataset>[_<split kind>][_<tag>]_<timestamp>/:
  weights/pvgg16_imagenet_pretrained_pc{1..5}_pmodule.pth   (same names as upstream: --weights-dir for eval)
  pcoder_c_sqrt.json, log.json, config.json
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
from src.c_sqrt_calibration import calibrate  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.features import VGG16Features  # noqa: E402
from src.load_predify import N_PCODERS, build_pvgg16, get_device  # noqa: E402
from src.train_decoder import hflip_batch, make_loader  # noqa: E402
from src.train_feedback import pmodules_of, reconstruction_losses  # noqa: E402

UPSTREAM = {"optimizer": "SGD", "lr": 1e-3, "weight_decay": 5e-4, "scheduler": None,
            "source": "external/predify/examples/PVGG16/train_config.toml L29-36; train_feedback_weights.py L89-96"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run", type=Path, required=True, help="decoder training run (gives dataset and split)")
    p.add_argument("--device", default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-crops", type=int, default=None, help="first N train / val crops (smoke runs only)")
    p.add_argument("--tag", default="")
    p.add_argument("--weights-dir", type=Path, default=ROOT / "weights/predify/weights_pvgg16_imagenet")
    p.add_argument("--external-dir", type=Path, default=ROOT / "external")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def val_loss(pms, feats, loader, device) -> list[float]:
    """Mean per-PCoder reconstruction loss over the val crops [5] (batch means weighted by batch size)."""
    tot, n = torch.zeros(N_PCODERS), 0
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            tot += reconstruction_losses(pms, feats, x).cpu() * len(x)
            n += len(x)
    return (tot / n).tolist()


def main() -> None:
    args = parse_args()
    train_dir = args.train_run if args.train_run.is_absolute() else ROOT / args.train_run
    targs = json.loads((train_dir / "config.json").read_text())["args"]
    kw = {"split_kind": targs["split_kind"]} if targs["dataset"] == "umd" else {}
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)

    sets = {s: build_dataset(targs["dataset"], s, **kw) for s in ("train", "val")}
    if args.n_crops is not None:
        sets = {s: Subset(d, list(range(min(args.n_crops, len(d))))) for s, d in sets.items()}
    train_loader = make_loader(sets["train"], args.batch_size, args.num_workers, shuffle=True, seed=args.seed)
    val_loader = make_loader(sets["val"], args.batch_size, args.num_workers)
    net = build_pvgg16(weights_dir=args.weights_dir, external_dir=args.external_dir, pcoder_type="PCoderN",
                       hp_set="fixed", device=device)
    pms = pmodules_of(net).train()
    pms.requires_grad_(True)
    feats = VGG16Features().to(device)
    opt = torch.optim.SGD(pms.parameters(), lr=UPSTREAM["lr"], weight_decay=UPSTREAM["weight_decay"])

    kind_tag = f"_{targs['split_kind']}" if targs["dataset"] == "umd" else ""
    name = f"train_feedback_{targs['dataset']}{kind_tag}" + (f"_{args.tag}" if args.tag else "")
    out = args.out_root / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    (out / "weights").mkdir(parents=True)
    print(f"Writing to {out} ({len(sets['train'])} train / {len(sets['val'])} val crops)", flush=True)

    log = [{"epoch": 0, "val_loss": val_loss(pms, feats, val_loader, device)}]       # ImageNet weights
    best = (sum(log[0]["val_loss"]), 0, copy.deepcopy(pms.state_dict()))
    print(f"epoch 0 (ImageNet feedback): val {best[0]:.5f} {np.round(log[0]['val_loss'], 5).tolist()}", flush=True)
    start, bad = time.perf_counter(), 0
    for epoch in range(1, args.epochs + 1):
        flip_gen = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        tr, n = torch.zeros(N_PCODERS), 0
        for batch in train_loader:
            img = batch["image"].to(device)
            x, _, _, _ = hflip_batch(img, img[:, :1], batch["valid"].to(device), flip_gen, 0.5)
            losses = reconstruction_losses(pms, feats, x)                             # [5]
            opt.zero_grad()
            losses.sum().backward()
            opt.step()
            tr += losses.detach().cpu() * len(x)
            n += len(x)
        assert all(math.isfinite(v) for v in tr.tolist()), "non-finite training loss"
        vl = val_loss(pms, feats, val_loader, device)
        log.append({"epoch": epoch, "train_loss": (tr / n).tolist(), "val_loss": vl,
                    "seconds": time.perf_counter() - start})
        print(f"epoch {epoch}: train {float((tr / n).sum()):.5f} | val {sum(vl):.5f} {np.round(vl, 5).tolist()} | "
              f"{time.perf_counter() - start:.0f} s", flush=True)
        if sum(vl) < best[0]:
            best, bad = (sum(vl), epoch, copy.deepcopy(pms.state_dict())), 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    pms.load_state_dict(best[2])
    for i, pm in enumerate(pms, start=1):
        torch.save({k: v.cpu() for k, v in pm.state_dict().items()},
                   out / "weights" / f"pvgg16_imagenet_pretrained_pc{i}_pmodule.pth")

    # sqrt(C) for the new weights: official procedure on 16 seeded train crops of this split.
    rows = sorted(int(r) for r in np.random.default_rng(0).choice(len(sets["train"]), size=16, replace=False))
    x16 = torch.stack([sets["train"][r]["image"] for r in rows])                     # [16, 3, 224, 224]
    values = calibrate(x16, 0, out / "weights", args.external_dir)
    ids = [sets["train"][r]["id"] for r in rows]
    (out / "pcoder_c_sqrt.json").write_text(json.dumps(
        {"c_sqrt": values, "c": [v * v for v in values], "temporary": False,
         "metadata": {"input": f"{targs['dataset']}{kind_tag} train crops (16, numpy seed 0)", "ids": ids,
                      "seed": 0, "device": "cpu", "cudnn": False, "weights": "weights/ in this folder"}},
        indent=2) + "\n")
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "dataset": targs["dataset"], **kw, "upstream_optimizer": UPSTREAM, "init": "ImageNet feedback weights",
              "loss": "sum over PCoders of MSE(pmodule_n(rep_n), rep_(n-1)), pc1 -> input; t = 0 reps; whole map",
              "best_epoch": best[1], "best_val_loss_sum": best[0], "c_sqrt": values,
              "n_train": len(sets["train"]), "n_val": len(sets["val"]), "git_commit": git_commit(),
              "torch": torch.__version__, "platform": platform.platform(),
              "cuda_device": torch.cuda.get_device_name() if device.type == "cuda" else None}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(f"best epoch {best[1]} (val {best[0]:.5f}); sqrt(C) = {np.round(values, 3).tolist()}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
