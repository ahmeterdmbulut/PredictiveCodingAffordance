"""Choose the filter-baseline parameters on validation (CLAUDE.md "Main experiment decisions", control 5).

  python scripts/select_filters.py --train-run results/train_decoder_iit_aff_<stamp> --device cuda
  python scripts/select_filters.py --train-run <run> --n-crops 64 --tag smoke

t = 0 only: plain VGG16 features (= PVGG16 t = 0) + the run's 3 decoders and category heads, on the
split's own val. For every (kind, severity) of the frozen configs/degradations.json (noise and blur;
occlusion has no filter) every filter grid point (configs/experiments.json "filters", weakest first,
"no filter" first) is evaluated on the same degraded crops. Selection, separately per metric:
argmax of seed-mean mIoU (from seed-mean summed counts) and of seed-mean top-1; ties -> weakest.
UMD novel has no category read-out: mIoU only.

Output results/filter_selection_<dataset>[_<split kind>][_<tag>]_<timestamp>/:
  config.json   args, grids, severities, clean check
  scores.json   per (kind, severity): grid points, mIoU and top-1 per seed and mean
  selected.json chosen point per (kind, severity, metric): needs the user's look before any test run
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
from scripts.plot_dataset_overlays import git_commit  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.decoder import downsample_valid  # noqa: E402
from src.degrade import degrade, seeded_gaussian_noise  # noqa: E402
from src.evaluate import load_heads  # noqa: E402
from src.features import VGG16Features  # noqa: E402
from src.filters import FILTERED_KINDS, apply_filter, filter_grid, select_point  # noqa: E402
from src.load_predify import get_device  # noqa: E402
from src.metrics import iou_f1, nanmean_last, pixel_counts  # noqa: E402
from src.train_decoder import make_loader  # noqa: E402

EXPERIMENTS = ROOT / "configs" / "experiments.json"


def _rel(p: Path) -> str:
    """Path relative to the repo if inside it (for printing)."""
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run", type=Path, required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-crops", type=int, default=None, help="first N val crops (smoke runs only)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--tag", default="")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


@torch.no_grad()
def run_points(feats, heads, loader, conditions: list[tuple[str, int, float]], grids: dict, device,
               log_every: int) -> dict:
    """Clean once, then every (condition, filter point) on every batch.
    Returns counts [C][P, S, K, 3] summed over crops, correct [C][P, S, N] (None without categories)."""
    n, S = len(loader.dataset), len(heads.decoders)
    K = heads.decoders[0].head.out_channels
    has_cat = heads.categories is not None
    out = {"clean_counts": np.zeros((S, K, 3), np.int64), "clean_correct": np.zeros((S, n), bool) if has_cat else None,
           "counts": [np.zeros((len(grids[k]), S, K, 3), np.int64) for k, _, _ in conditions],
           "correct": [np.zeros((len(grids[k]), S, n), bool) if has_cat else None for k, _, _ in conditions]}
    row, start, n_eval = 0, time.perf_counter(), 1 + sum(len(grids[k]) for k, _, _ in conditions)

    def read_out(x: torch.Tensor, target, valid, w, labels, counts: np.ndarray, correct, b: int) -> None:
        z = heads.std(feats(x))
        assert torch.isfinite(z[-1]).all(), "non-finite features"
        for s in range(S):
            counts[s] += pixel_counts(heads.decoders[s](z), target, valid).sum(0).cpu().numpy()
            if correct is not None:
                cat = heads.categories[s](z, w)
                assert torch.isfinite(cat).all(), "non-finite category logits"
                correct[s, row:row + b] = (cat.argmax(1).cpu() == labels).numpy()

    for i_batch, batch in enumerate(loader, start=1):
        x, target = batch["image"].to(device), batch["target"].to(device)
        valid, content = batch["valid"].to(device), batch["content"].to(device)
        uids, b, labels = batch["uid"].tolist(), len(x), batch["category"]
        w = downsample_valid(valid)
        eps = seeded_gaussian_noise(uids, tuple(x.shape[1:])).to(device)
        read_out(x, target, valid, w, labels, out["clean_counts"], out["clean_correct"], b)
        for c, (kind, _, param) in enumerate(conditions):
            xd, _ = degrade(x, content, uids, kind, param, eps=eps)
            for ip, point in enumerate(grids[kind]):
                corr = out["correct"][c][ip] if has_cat else None
                read_out(apply_filter(xd, content, kind, point), target, valid, w, labels, out["counts"][c][ip], corr, b)
        row += b
        if log_every and (i_batch % log_every == 0 or row == n):
            el = time.perf_counter() - start
            print(f"batch {i_batch}/{len(loader)} | {row}/{n} crops | {el:.0f} s | "
                  f"{1000 * el / row / n_eval:.2f} ms per crop and point", flush=True)
    assert row == n
    out["seconds"] = time.perf_counter() - start
    return out


def miou_seed_mean(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """counts [..., S, K, 3] -> (mIoU per seed [..., S], mIoU of seed-mean counts [...])."""
    return nanmean_last(iou_f1(counts)[0]), nanmean_last(iou_f1(counts.mean(axis=-3))[0])


def main() -> None:
    args = parse_args()
    train_dir = args.train_run if args.train_run.is_absolute() else ROOT / args.train_run
    tcfg = json.loads((train_dir / "config.json").read_text())
    targs = tcfg["args"]
    exp = json.loads(EXPERIMENTS.read_text())
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)

    kw = {"split_kind": targs["split_kind"]} if targs["dataset"] == "umd" else {}
    ds = build_dataset(targs["dataset"], "val", **kw)
    sub = ds if args.n_crops is None else Subset(ds, list(range(min(args.n_crops, len(ds)))))
    loader = make_loader(sub, args.batch_size, args.num_workers)
    feats = VGG16Features().to(device)
    heads = load_heads(train_dir, tcfg, device)
    grids = {k: filter_grid(k, exp["filters"]) for k in FILTERED_KINDS}
    conditions = [(k, s, severity_value(FROZEN_DEGRADATIONS, targs["dataset"], k, s))
                  for k in FILTERED_KINDS for s in (1, 2, 3, 4)]

    kind_tag = f"_{targs['split_kind']}" if targs["dataset"] == "umd" else ""
    name = f"filter_selection_{targs['dataset']}{kind_tag}" + (f"_{args.tag}" if args.tag else "")
    out = args.out_root / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    n_eval = 1 + sum(len(grids[k]) for k, _, _ in conditions)
    print(f"Writing to {_rel(out)} ({len(sub)} crops, {n_eval} evaluations per crop)", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    res = run_points(feats, heads, loader, conditions, grids, device, args.log_every)

    has_cat = heads.categories is not None
    clean_seeds, clean_mean = miou_seed_mean(res["clean_counts"])
    scores, selected = {}, {}
    for c, (kind, sev, param) in enumerate(conditions):
        m_seeds, m_mean = miou_seed_mean(res["counts"][c])                     # [P, S], [P]
        key = f"{kind}_s{sev}"
        scores[key] = {"param": param, "points": grids[kind], "miou_mean": m_mean.tolist(), "miou_seeds": m_seeds.tolist()}
        selected[key] = {"param": param}
        metrics = [("miou", m_mean)]
        if has_cat:
            t_seeds = res["correct"][c].mean(axis=2)                           # [P, S]
            scores[key] |= {"top1_mean": t_seeds.mean(1).tolist(), "top1_seeds": t_seeds.tolist()}
            metrics.append(("top1", t_seeds.mean(1)))
        for metric, vals in metrics:
            i = select_point(vals)
            selected[key][metric] = {"index": i, "filter": grids[kind][i], "val_score": float(vals[i]),
                                     "val_score_no_filter": float(vals[0]), "gain_vs_no_filter": float(vals[i] - vals[0])}

    clean_check = {}
    if args.n_crops is None and has_cat:                        # clean point vs the training-time val pass
        labels = np.array([int(r["category"]) for r in ds.records])
        for s, seed in enumerate(heads.seeds):
            ref = np.load(train_dir / f"seed{seed}" / "val_t0.npz")
            clean_check[str(seed)] = {"same_correct_crops": bool(((ref["cat_logits"].argmax(1) == labels)
                                                                  == res["clean_correct"][s]).all()),
                                      "same_counts": bool((ref["counts"].sum(0) == res["clean_counts"][s]).all())}
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
              | {"out_root": "results", "train_run": train_dir.relative_to(ROOT).as_posix()},
              "dataset": targs["dataset"], **kw, "split": "val", "n_crops": len(sub), "seeds": heads.seeds,
              "model": "plain VGG16 features (= PVGG16 t = 0) + trained heads", "grids": grids,
              "conditions": [{"kind": k, "severity": s, "param": p} for k, s, p in conditions],
              "selection": exp["filters"]["selection"], "clean_miou_seed_mean": float(clean_mean),
              "clean_top1_mean": float(res["clean_correct"].mean()) if has_cat else None,
              "clean_check": clean_check, "seconds": res["seconds"], "git_commit": git_commit(),
              "torch": torch.__version__, "platform": platform.platform(),
              "cuda_device": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "gpu_max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    (out / "selected.json").write_text(json.dumps(
        {"status": "SELECTED on val by the frozen rule; show to the user before any test run",
         "dataset": targs["dataset"], **kw, "train_run": config["args"]["train_run"], "n_crops": len(sub),
         "selected": selected}, indent=2) + "\n")
    for key, sel in selected.items():
        txt = " | ".join(f"{m}: {sel[m]['filter']} ({100 * sel[m]['val_score_no_filter']:.2f} -> "
                         f"{100 * sel[m]['val_score']:.2f})" for m in ("miou", "top1") if m in sel)
        print(f"{key} ({sel['param']}): {txt}")
    print(f"clean check: {clean_check}; {res['seconds'] / 60:.1f} min")
    print(f"Saved to {_rel(out)}")


if __name__ == "__main__":
    main()
