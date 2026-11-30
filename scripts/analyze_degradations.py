"""Effect of the approved degradations on val at t = 0 (descriptive, for notebooks/04_degradations.ipynb).

  python scripts/analyze_degradations.py --train-run results/train_decoder_iit_aff_<stamp>
  python scripts/analyze_degradations.py --train-run results/train_decoder_umd_category_<stamp>

Plain VGG16 features (equal to PVGG16 t = 0) + the run's 3 decoders and category heads. Conditions:
clean + every kind x severity of configs/degradations.json (13). Val only; no PC (t > 0) here.

Output results/degrade_effects_<dataset>[_<split kind>]_<timestamp>/:
  summary.json   per condition: param, top-1 and mIoU (seed mean; per seed; per group), per-class IoU
                 (seed mean), occlusion: mIoU on occluded / visible pixels; per class: median part share
  pred_<kind>.png  seeded val crops (independent of predictions): ground truth | decoder (seed 0) on the
                 clean and degraded input s1..s4; caption: param, predicted category, crop mIoU
  config.json
  counts.npz     per-crop counts [C, S, N, K, 3], correct [C, S, N], occluded / visible counts, ids, groups
"""
from __future__ import annotations

import argparse
import json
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
from scripts.plot_dataset_overlays import denormalize, git_commit, legend, repo_relative, target_panel  # noqa: E402
from scripts.plot_decoder_predictions import decoder_panel, row, stack  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.decoder import downsample_valid  # noqa: E402
from src.degrade import KINDS, degrade, occlusion_ranks, seeded_gaussian_noise  # noqa: E402
from src.evaluate import load_heads  # noqa: E402
from src.features import VGG16Features  # noqa: E402
from src.load_predify import get_device  # noqa: E402
from src.metrics import iou_f1, nanmean_last, pixel_counts  # noqa: E402
from src.train_decoder import make_loader  # noqa: E402

FROZEN = ROOT / "configs" / "degradations.json"
STRIP = 14                                   # caption strip under each prediction panel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run", type=Path, required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-crops", type=int, default=None, help="first N val crops (smoke runs only)")
    p.add_argument("--n-figure", type=int, default=3, help="figure crops per group (IIT-AFF) / in total (UMD)")
    p.add_argument("--seed", type=int, default=0, help="figure crop selection seed")
    p.add_argument("--decoder-seed-index", type=int, default=0, help="which seed's heads draw the figures")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def conditions(dataset: str) -> list[tuple[str, int, float]]:
    """[(kind, severity, param)]: clean first, then every kind's s1..s4 from the frozen config."""
    sev = json.loads(FROZEN.read_text())[dataset]["severities"]
    return [("none", 0, 0.0)] + [(k, s, float(v)) for k in KINDS for s, v in enumerate(sev[k], start=1)]


def miou(counts: np.ndarray) -> np.ndarray:
    """counts [..., K, 3] summed over crops -> mIoU [...] (classes absent and never predicted left out)."""
    return nanmean_last(iou_f1(counts)[0])


@torch.no_grad()
def run(feats, heads, loader, conds, device: torch.device) -> dict:
    """Every condition on every batch -> per-crop counts [C, S, N, K, 3], correct [C, S, N],
    occluded / visible counts [C, S, N, K, 3] (zero for other kinds)."""
    n, C, S = len(loader.dataset), len(conds), len(heads.decoders)
    K = heads.decoders[0].head.out_channels
    counts = np.zeros((C, S, n, K, 3), np.int32)
    counts_occ, counts_vis = np.zeros_like(counts), np.zeros_like(counts)
    correct = np.zeros((C, S, n), bool)
    gt_pixels, valid_pixels = np.zeros((n, K), np.int64), np.zeros(n, np.int64)
    ids, groups, row_i, start = [], [], 0, time.perf_counter()
    for batch in loader:
        x, target = batch["image"].to(device), batch["target"].to(device)
        valid, content = batch["valid"].to(device), batch["content"].to(device)
        uids, b = batch["uid"].tolist(), len(x)
        sl = slice(row_i, row_i + b)
        gt_pixels[sl] = ((target > 0.5) & valid[:, None]).sum((2, 3)).cpu().numpy()
        valid_pixels[sl] = valid.sum((1, 2)).cpu().numpy()
        eps = seeded_gaussian_noise(uids, tuple(x.shape[1:])).to(device)
        rank = occlusion_ranks(content, uids).to(device)
        w = downsample_valid(valid)
        for ci, (kind, _, param) in enumerate(conds):
            xd, occ = degrade(x, content, uids, kind, param, eps=eps, rank=rank)
            z = heads.std(feats(xd))
            for s in range(S):
                logits = heads.decoders[s](z)                                     # [B, K, S, S]
                counts[ci, s, sl] = pixel_counts(logits, target, valid).cpu().numpy()
                if occ is not None:
                    counts_occ[ci, s, sl] = pixel_counts(logits, target, valid & occ).cpu().numpy()
                    counts_vis[ci, s, sl] = pixel_counts(logits, target, valid & ~occ).cpu().numpy()
                if heads.categories is not None:
                    cat = heads.categories[s](z, w)
                    correct[ci, s, sl] = (cat.argmax(1).cpu() == batch["category"]).numpy()
        ids += list(batch["id"])
        groups += list(batch["group"])
        row_i += b
    assert row_i == n
    print(f"{n} crops x {C} conditions in {time.perf_counter() - start:.0f} s", flush=True)
    return {"counts": counts, "counts_occ": counts_occ, "counts_vis": counts_vis, "correct": correct,
            "gt_pixels": gt_pixels, "valid_pixels": valid_pixels, "ids": np.array(ids), "groups": np.array(groups)}


def summarize(res: dict, conds, names: tuple[str, ...], has_cat: bool) -> dict:
    """Seed-mean numbers per condition (mIoU from counts summed over crops, then mean over seeds)."""
    groups = sorted(set(res["groups"].tolist()))
    share = res["gt_pixels"] / np.maximum(res["valid_pixels"], 1)[:, None]          # [N, K] part share of crop
    out = {"classes": list(names), "groups": {g: int((res["groups"] == g).sum()) for g in groups},
           "median_part_share": {n: float(np.median(share[res["gt_pixels"][:, k] > 0, k]))
                                 for k, n in enumerate(names)},
           "conditions": []}
    for ci, (kind, sev, param) in enumerate(conds):
        c = res["counts"][ci]                                                       # [S, N, K, 3]
        iou = iou_f1(c.sum(1))[0]                                                   # [S, K]
        d = {"kind": kind, "severity": sev, "param": param,
             "miou": float(miou(c.sum(1)).mean()), "miou_seeds": miou(c.sum(1)).tolist(),
             "iou_per_class": dict(zip(names, np.nanmean(iou, 0).tolist())),
             "groups": {g: {"miou": float(miou(c[:, res["groups"] == g].sum(1)).mean())} for g in groups}}
        if has_cat:
            d["top1"] = float(res["correct"][ci].mean())
            d["top1_seeds"] = res["correct"][ci].mean(1).tolist()
            for g in groups:
                d["groups"][g]["top1"] = float(res["correct"][ci][:, res["groups"] == g].mean())
        if kind == "occlusion":
            d["miou_occluded"] = float(miou(res["counts_occ"][ci].sum(1)).mean())
            d["miou_visible"] = float(miou(res["counts_vis"][ci].sum(1)).mean())
        out["conditions"].append(d)
    return out


def captioned(panel: Image.Image, text: str) -> Image.Image:
    """Panel with a caption strip below."""
    img = Image.new("RGB", (panel.width, panel.height + STRIP), "white")
    img.paste(panel, (0, 0))
    ImageDraw.Draw(img).text((2, panel.height + 1), text, fill="black")
    return img


@torch.no_grad()
def figure_row(sample: dict, kind: str, conds, feats, heads, si: int, names, cat_names, device) -> Image.Image:
    """Ground truth | decoder on clean | decoder on s1..s4 of one kind, for one crop."""
    x, content, uid = sample["image"][None].to(device), sample["content"][None].to(device), [sample["uid"]]
    target, valid = sample["target"][None].to(device), sample["valid"][None].to(device)
    rank = occlusion_ranks(content, uid).to(device) if kind == "occlusion" else None
    panels = [captioned(target_panel(sample, names), "ground truth")]
    for k, sev, param in [c for c in conds if c[0] in ("none", kind)]:
        xd, _ = degrade(x, content, uid, k, param, rank=rank)
        z = heads.std(feats(xd))
        logits = heads.decoders[si](z)
        m = miou(pixel_counts(logits, target, valid)[0].cpu().numpy())
        cap = ("clean" if k == "none" else f"s{sev}: {param:g}") + f" | mIoU {100 * m:.0f}"
        if heads.categories is not None:
            cap += f" | {cat_names[int(heads.categories[si](z, downsample_valid(valid)).argmax(1))]}"
        shown = {"image": xd[0].cpu(), "valid": sample["valid"]}
        panels.append(captioned(decoder_panel(shown, logits[0].cpu(), names), cap))
    true_cat = f" | true: {cat_names[sample['category']]}" if heads.categories is not None else ""
    return row(panels, f"{sample['id']} ({sample.get('group', 'umd')}){true_cat}")


def main() -> None:
    args = parse_args()
    train_dir = args.train_run if args.train_run.is_absolute() else ROOT / args.train_run
    tcfg = json.loads((train_dir / "config.json").read_text())
    targs = tcfg["args"]
    dataset, umd = targs["dataset"], targs["dataset"] == "umd"
    kw = {"split_kind": targs["split_kind"]} if umd else {}
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = False
    ds = build_dataset(dataset, "val", **kw)
    sub = ds if args.n_crops is None else Subset(ds, list(range(min(args.n_crops, len(ds)))))
    feats = VGG16Features().to(device)
    heads = load_heads(train_dir, tcfg, device)
    conds = conditions(dataset)
    names, cat_names = ds.affordance_names, ds.category_names

    tag = f"_{targs['split_kind']}" if umd else ""
    out = args.out_root / f"degrade_effects_{dataset}{tag}{'_smoke' if args.n_crops else ''}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    print(f"Writing to {out.relative_to(ROOT).as_posix()} ({len(sub)} crops, {len(conds)} conditions)", flush=True)

    res = run(feats, heads, make_loader(sub, args.batch_size, args.num_workers), conds, device)
    summary = summarize(res, conds, names, heads.categories is not None)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    np.savez_compressed(out / "counts.npz", **res)

    # Figures: seeded crops, chosen before looking at any prediction.
    rng = np.random.default_rng(args.seed)
    grp = res["groups"]
    if umd:
        idx = sorted(rng.choice(len(sub), size=min(args.n_figure, len(sub)), replace=False).tolist())
    else:
        idx = sorted(i for g in sorted(set(grp.tolist()))
                     for i in rng.choice(np.flatnonzero(grp == g), size=min(args.n_figure, int((grp == g).sum())),
                                         replace=False).tolist())
    samples = [sub[i] for i in idx]
    si = args.decoder_seed_index
    for kind in KINDS:
        rows = [figure_row(s, kind, conds, feats, heads, si, names, cat_names, device) for s in samples]
        title = (f"{kind}: decoder seed {heads.seeds[si]} at t = 0 on clean and s1..s4 (val, seeded crops) | "
                 "panel caption: param | crop mIoU over its classes | predicted category")
        stack([legend(names)] + rows, title).save(out / f"pred_{kind}.png")

    (out / "config.json").write_text(json.dumps({
        "args": {k: repo_relative(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "dataset": dataset, **kw, "split": "val", "n_crops": len(sub), "t": 0,
        "features": "plain VGG16 (== PVGG16 t = 0)", "seeds": heads.seeds,
        "conditions": [{"kind": k, "severity": s, "param": p} for k, s, p in conds],
        "degradation_config": repo_relative(FROZEN), "figure_rows": idx, "figure_ids": [s["id"] for s in samples],
        "git_commit": git_commit(), "torch": torch.__version__}, indent=2) + "\n")
    print(f"Saved to {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
