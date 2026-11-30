"""Calibrate degradation severities on validation (CLAUDE.md "Degradation decisions").

  python scripts/calibrate_degradations.py --train-run results/train_decoder_iit_aff_<stamp> --device cuda
  python scripts/calibrate_degradations.py --train-run results/train_decoder_umd_category_<stamp> --device cuda
  python scripts/calibrate_degradations.py --train-run <run> --n-crops 64 --tag smoke

t = 0 only: plain VGG16 features (equal to PVGG16 t = 0, tests/test_features.py) + the run's 3 category
heads and 3 decoders. Data is loaded once: for every batch all grid points of all kinds are evaluated
(degradation on the GPU). Calibration uses the seed-mean category top-1; affordance mIoU (seed mean of
summed counts) is logged at every grid point, descriptive only.

Output results/degrade_calibration_<dataset>[_<split kind>][_<tag>]_<timestamp>/:
  config.json      args, grids, checks (content == valid, clean top-1 vs training val)
  curves.json      per kind: params, top-1 per seed and mean, mIoU per seed and mean, per group
  curves.png       top-1 and mIoU vs parameter, targets and proposed severities
  proposed.json    PROPOSED severities (needs the user's approval before configs/degradations.json)
  occlusion_coverage.json   actual covered share per p (mean, min, max over crops)
  per_crop.npz     correct [n_points, S, N] bool, ids, groups, points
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
from PIL import Image, ImageDraw
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_dataset_overlays import git_commit  # noqa: E402
from src.calibration import DROPS, GRIDS, RISE_TOL_PP, grid, monotonicity_violations, severity_for_targets, targets  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.decoder import downsample_valid  # noqa: E402
from src.degrade import KINDS, degrade, occlusion_masks, occlusion_ranks, seeded_gaussian_noise  # noqa: E402
from src.evaluate import load_heads  # noqa: E402
from src.features import VGG16Features  # noqa: E402
from src.load_predify import get_device  # noqa: E402
from src.metrics import iou_f1, nanmean_last, pixel_counts  # noqa: E402
from src.train_decoder import make_loader  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run", type=Path, required=True)
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-crops", type=int, default=None, help="first N val crops (smoke runs only)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--grid", nargs=3, type=float, default=None, metavar=("LO", "HI", "STEP"),
                   help="DIAGNOSTIC ONLY: replace the frozen grid of the (single) --kinds entry; "
                        "the proposal is then marked diagnostic")
    p.add_argument("--tag", default="")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def grid_points(kinds: list[str]) -> list[tuple[str, float]]:
    """Clean once, then every non-zero grid value of every kind (GRIDS, possibly overridden in main)."""
    return [("none", 0.0)] + [(k, float(v)) for k in kinds for v in grid(k)[1:]]


@torch.no_grad()
def run_grid(feats: VGG16Features, heads, loader, points: list[tuple[str, float]], groups: list[str],
             device: torch.device, log_every: int) -> dict:
    """Every grid point on every batch -> per-crop correct [P, S, N], counts per group [P, G, S, K, 3],
    occlusion coverage [P, N] (NaN for other kinds), content-vs-valid mismatch pixels."""
    n, P, S = len(loader.dataset), len(points), len(heads.decoders)
    K = heads.decoders[0].head.out_channels
    correct = np.zeros((P, S, n), bool)
    counts = np.zeros((P, len(groups), S, K, 3), np.int64)
    coverage = np.full((P, n), np.nan)
    ids, crop_groups, mismatch, row = [], [], 0, 0
    start = time.perf_counter()
    for i_batch, batch in enumerate(loader, start=1):
        x, target = batch["image"].to(device), batch["target"].to(device)
        valid, content = batch["valid"].to(device), batch["content"].to(device)
        uids, b = batch["uid"].tolist(), len(x)
        mismatch += int((valid != content).sum())
        g_idx = torch.tensor([groups.index(g) for g in batch["group"]])
        eps = seeded_gaussian_noise(uids, tuple(x.shape[1:])).to(device)          # [B, 3, S, S], one per batch
        rank = occlusion_ranks(content, uids).to(device) if any(k == "occlusion" for k, _ in points) else None
        w = downsample_valid(valid)
        for ip, (kind, param) in enumerate(points):
            xd, _ = degrade(x, content, uids, kind, param, eps=eps, rank=rank)
            z = heads.std(feats(xd))
            assert torch.isfinite(z[-1]).all(), f"non-finite features at {kind} {param}"
            for s in range(S):
                logits = heads.decoders[s](z)                                     # [B, K, S, S]
                c = pixel_counts(logits, target, valid).cpu()                     # [B, K, 3]
                counts[ip, :, s] += np.stack([c[g_idx == g].sum(0).numpy() for g in range(len(groups))])
                cat = heads.categories[s](z, w)                                   # [B, n_cat]
                assert torch.isfinite(cat).all(), f"non-finite logits at {kind} {param}"
                correct[ip, s, row:row + b] = (cat.argmax(1).cpu() == batch["category"]).numpy()
            if kind == "occlusion":
                coverage[ip, row:row + b] = occlusion_masks(rank, param)[1].numpy()
        ids += list(batch["id"])
        crop_groups += list(batch["group"])
        row += b
        if log_every and (i_batch % log_every == 0 or row == n):
            el = time.perf_counter() - start
            mem = f", GPU max {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if device.type == "cuda" else ""
            print(f"batch {i_batch}/{len(loader)} | {row}/{n} crops | {el:.0f} s | "
                  f"{1000 * el / row / P:.2f} ms per crop and point{mem}", flush=True)
    assert row == n
    return {"correct": correct, "counts": counts, "coverage": coverage, "ids": np.array(ids),
            "groups": np.array(crop_groups), "mismatch": mismatch, "seconds": time.perf_counter() - start}


def miou(counts: np.ndarray) -> np.ndarray:
    """counts [..., K, 3] summed -> mIoU [...]."""
    return nanmean_last(iou_f1(counts)[0])


def kind_curves(res: dict, points: list[tuple[str, float]], kind: str, groups: list[str]) -> dict:
    """Curve of one kind including the shared clean point (param 0)."""
    idx = [0] + [i for i, (k, _) in enumerate(points) if k == kind]
    top1 = res["correct"][idx].mean(axis=2)                                  # [n, S]
    m = miou(res["counts"][idx].sum(axis=1))                                 # [n, S]
    out = {"params": [points[i][1] for i in idx],
           "top1_mean": top1.mean(1).tolist(), "top1_seeds": top1.T.tolist(),
           "miou_mean": m.mean(1).tolist(), "miou_seeds": m.T.tolist(), "groups": {}}
    for gi, g in enumerate(groups):
        sel = res["groups"] == g
        out["groups"][g] = {"n_crops": int(sel.sum()),
                            "top1_mean": res["correct"][idx][:, :, sel].mean(axis=(1, 2)).tolist(),
                            "miou_mean": miou(res["counts"][idx][:, gi]).mean(1).tolist()}
    return out


def propose(curves: dict, kinds: list[str]) -> tuple[dict, dict]:
    """Severities per kind (or a stop status) from the seed-mean top-1 curves."""
    clean = curves[kinds[0]]["top1_mean"][0]
    tgt = targets(clean)
    sev, status = {}, {}
    for k in kinds:
        params, acc = np.array(curves[k]["params"]), np.array(curves[k]["top1_mean"])
        viol = monotonicity_violations(params, acc)
        curves[k]["rises"] = viol
        stops = [v for v in viol if v["stop"]]
        if stops:
            status[k] = f"STOP: top-1 rises by {stops[0]['rise_pp']:.2f} pp > {RISE_TOL_PP} pp at param {stops[0]['param']}"
            continue
        try:
            sev[k] = severity_for_targets(params, acc, tgt)
            status[k] = "ok" + (f" ({len(viol)} rise(s) <= {RISE_TOL_PP} pp, reported)" if viol else "")
        except ValueError as e:
            status[k] = f"STOP: {e}"
    return {"clean_top1": clean, "drops": list(DROPS), "target_top1": tgt.tolist(), "severities": sev}, status


def plot_curves(curves: dict, proposal: dict, kinds: list[str], title: str, path: Path) -> None:
    """One panel per kind: seed-mean top-1 (dark blue) and mIoU (orange) vs param, both 0..1 on one axis;
    dashed grey = target top-1 values, short ticks on the x axis = proposed severities."""
    W, H, L, R, T, B = 360, 260, 44, 12, 30, 36
    img = Image.new("RGB", (W * len(kinds), H + 24), "white")
    d = ImageDraw.Draw(img)
    d.text((6, 4), title, fill=(20, 20, 20))
    for j, k in enumerate(kinds):
        ox, oy = j * W, 24
        c = curves[k]
        p = np.array(c["params"])
        lo, hi = p.min(), p.max()
        X = lambda v: ox + L + (v - lo) / (hi - lo) * (W - L - R)            # noqa: E731
        Y = lambda a: oy + T + (1 - a) * (H - T - B)                         # noqa: E731
        for a in np.linspace(0, 1, 6):                                       # recessive grid
            d.line([(X(lo), Y(a)), (X(hi), Y(a))], fill=(232, 232, 232))
            d.text((ox + 6, Y(a) - 6), f"{a:.1f}", fill=(110, 110, 110))
        d.line([(X(lo), Y(0)), (X(hi), Y(0))], fill=(150, 150, 150))
        for t in proposal["target_top1"]:
            for x0 in np.arange(X(lo), X(hi), 8):
                d.line([(x0, Y(t)), (min(x0 + 4, X(hi)), Y(t))], fill=(160, 160, 160))
        for key, col in (("top1_mean", (31, 78, 140)), ("miou_mean", (214, 120, 30))):
            d.line([(X(v), Y(a)) for v, a in zip(p, c[key])], fill=col, width=2)
        for v in proposal["severities"].get(k, []):
            d.line([(X(v), Y(0) - 6), (X(v), Y(0) + 6)], fill=(20, 20, 20), width=2)
        for v in np.linspace(lo, hi, 5):
            d.text((X(v) - 10, Y(0) + 8), f"{v:g}", fill=(110, 110, 110))
        d.text((ox + L, oy + 8), f"{k}  (top-1 blue, mIoU orange)", fill=(20, 20, 20))
        sev = ", ".join(f"{v:g}" for v in proposal["severities"].get(k, [])) or "none (see status)"
        d.text((ox + L, oy + H - 16), f"severities: {sev}", fill=(20, 20, 20))
    img.save(path)


def main() -> None:
    args = parse_args()
    train_dir = args.train_run if args.train_run.is_absolute() else ROOT / args.train_run
    tcfg = json.loads((train_dir / "config.json").read_text())
    targs = tcfg["args"]
    assert tcfg["num_categories"], "calibration needs a category read-out (UMD novel uses UMD category's values)"
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)

    kw = {"split_kind": targs["split_kind"]} if targs["dataset"] == "umd" else {}
    ds = build_dataset(targs["dataset"], "val", **kw)
    sub = ds if args.n_crops is None else Subset(ds, list(range(min(args.n_crops, len(ds)))))
    loader = make_loader(sub, args.batch_size, args.num_workers)
    feats = VGG16Features().to(device)
    heads = load_heads(train_dir, tcfg, device)
    groups = sorted({r.get("group", "umd") for r in ds.records})
    if args.grid is not None:                                  # diagnostic grid, never a proposal
        assert len(args.kinds) == 1 and args.grid[0] == 0, "--grid needs one kind and LO = 0"
        GRIDS[args.kinds[0]] = tuple(args.grid)
        args.tag = args.tag or "diagnostic"
    points = grid_points(args.kinds)

    kind_tag = f"_{targs['split_kind']}" if targs["dataset"] == "umd" else ""
    name = f"degrade_calibration_{targs['dataset']}{kind_tag}" + (f"_{args.tag}" if args.tag else "")
    out = args.out_root / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Writing to {out.relative_to(ROOT).as_posix()} ({len(sub)} crops, {len(points)} grid points)", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    res = run_grid(feats, heads, loader, points, groups, device, args.log_every)
    curves = {k: kind_curves(res, points, k, groups) for k in args.kinds}
    proposal, status = propose(curves, args.kinds)

    clean_check = {}
    if args.n_crops is None:                                   # clean point vs the training-time val pass
        labels = np.array([int(r["category"]) for r in ds.records])
        for s, seed in enumerate(heads.seeds):
            ref = np.load(train_dir / f"seed{seed}" / "val_t0.npz")
            ref_correct = ref["cat_logits"].argmax(1) == labels
            clean_check[str(seed)] = {"top1": float(res["correct"][0, s].mean()), "train_val_top1": float(ref_correct.mean()),
                                      "same_correct_crops": bool((ref_correct == res["correct"][0, s]).all())}
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
              | {"out_root": "results", "train_run": train_dir.relative_to(ROOT).as_posix()},
              "dataset": targs["dataset"], **kw, "split": "val", "n_crops": len(sub), "seeds": heads.seeds,
              "model": "plain VGG16 features (= PVGG16 t = 0) + trained heads", "grids": {k: GRIDS[k] for k in args.kinds},
              "n_points": len(points), "drops": list(DROPS), "rise_tol_pp": RISE_TOL_PP,
              "content_valid_mismatch_pixels": res["mismatch"], "clean_check": clean_check,
              "seconds": res["seconds"], "git_commit": git_commit(), "torch": torch.__version__,
              "platform": platform.platform(),
              "cuda_device": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "gpu_max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "curves.json").write_text(json.dumps(curves, indent=2) + "\n")
    (out / "proposed.json").write_text(json.dumps(
        {"status": ("DIAGNOSTIC grid (not the frozen one): not a proposal" if args.grid is not None else
                    "PROPOSED, not approved: do not copy to configs/degradations.json without the user's go-ahead"),
         "dataset": targs["dataset"], **kw, "train_run": config["args"]["train_run"], "n_crops": len(sub),
         **proposal, "kind_status": status}, indent=2) + "\n")
    if "occlusion" in args.kinds:
        occ = [(p, res["coverage"][i]) for i, (k, p) in enumerate(points) if k == "occlusion"]
        (out / "occlusion_coverage.json").write_text(json.dumps(
            {f"{p:g}": {"mean": float(c.mean()), "min": float(c.min()), "max": float(c.max())} for p, c in occ},
            indent=2) + "\n")
    np.savez_compressed(out / "per_crop.npz", correct=res["correct"], ids=res["ids"], groups=res["groups"],
                        points=np.array([f"{k}:{p:g}" for k, p in points]))
    plot_curves(curves, proposal, args.kinds, f"{name} (val, t = 0, seed mean, {len(sub)} crops)", out / "curves.png")

    print(f"clean top-1 {proposal['clean_top1']:.4f}, targets {[round(t, 4) for t in proposal['target_top1']]}")
    for k in args.kinds:
        print(f"{k}: {status[k]} | severities {proposal['severities'].get(k)}")
    print(f"content != valid pixels: {res['mismatch']}; {res['seconds'] / 60:.1f} min")
    print(f"Saved to {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
