"""Decoder predictions vs ground truth vs object-mask oracle, for looking at val results by eye (PIL only).

  python scripts/plot_decoder_predictions.py --train-run results/train_decoder_iit_aff_<stamp> \
      --objmask-run results/objmask_iit_aff_val_<stamp>

Clean val crops, t = 0, one decoder seed (default 0). Features from plain VGG16 (equal to PVGG16 t = 0,
tests/test_features.py). Crops are picked with a fixed seed, independent of the predictions (no
cherry-picking). Per-crop IoU in captions is for illustration only; reported metrics sum counts over
the whole split.

Figures (results/decoder_predictions[_umd_<split kind>]_<timestamp>/):
  overview_<group>.png  IIT-AFF: one row per crop (n per group: imagenet, lab); UMD: overview_tools.png,
                        one seeded frame per val tool. Panels: input | ground truth | decoder (strongest
                        positive class per pixel) | oracle silhouette (every present affordance predicted over it)
  per_affordance_<name>.png  per affordance, crops that contain it: input | ground truth of that class |
                        decoder sigmoid (white = 1) | decoder errors | oracle errors
                        (errors: TP green, FP red, FN blue; not-valid dark grey)
  crops.json            per shown crop: id, group, category, and per-class TP/FP/FN of decoder and oracle
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_dataset_overlays import (  # noqa: E402
    INVALID_RGB, blend, color_lut, denormalize, git_commit, legend, repo_relative, target_panel,
)
from src.baselines import object_mask_counts, silhouette  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.decoder import AffordanceDecoder, CategoryReadout, FeatureStandardizer, downsample_valid  # noqa: E402
from src.features import VGG16Features  # noqa: E402
from src.load_predify import get_device  # noqa: E402
from src.metrics import iou_f1, pixel_counts  # noqa: E402

TP_RGB, FP_RGB, FN_RGB = (0, 200, 0), (230, 0, 0), (0, 90, 255)
CAPTION, GAP = 16, 8


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run", type=Path, required=True)
    p.add_argument("--objmask-run", type=Path, required=True, help="oracle run on the same split (gt_pixels, ids)")
    p.add_argument("--decoder-seed", type=int, default=0)
    p.add_argument("--n-per-group", type=int, default=6)
    p.add_argument("--n-per-affordance", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="crop selection seed")
    p.add_argument("--device", default=None)
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


@torch.no_grad()
def predict(sample: dict, feats: VGG16Features, std: FeatureStandardizer, dec: AffordanceDecoder,
            cat: CategoryReadout | None, device: torch.device) -> dict:
    """One crop -> logits [K, S, S], decoder / oracle counts [K, 3], predicted category (or None)."""
    x = sample["image"][None].to(device)                               # [1, 3, S, S]
    target, valid = sample["target"][None].to(device), sample["valid"][None].to(device)
    z = std(feats(x))
    logits = dec(z)                                                     # [1, K, S, S]
    out = {"logits": logits[0].cpu(), "dec_counts": pixel_counts(logits, target, valid)[0].cpu().numpy(),
           "oracle_counts": object_mask_counts(target, valid)[0].cpu().numpy(),
           "silhouette": silhouette(target, valid)[0].cpu()}
    out["cat_pred"] = int(cat(z, downsample_valid(valid)).argmax(1)) if cat is not None else None
    return out


def decoder_panel(sample: dict, logits: torch.Tensor, names: tuple[str, ...]) -> Image.Image:
    """Input + strongest positive class per pixel (logit > 0); not-valid dark grey."""
    pos = logits > 0                                                    # [K, S, S]
    ids = np.where(pos.any(0).numpy(), logits.argmax(0).numpy() + 1, 0)
    rgb = blend(denormalize(sample["image"]), ids, color_lut(names))
    rgb[~sample["valid"].numpy()] = INVALID_RGB
    return Image.fromarray(rgb)


def silhouette_panel(sample: dict, sil: torch.Tensor) -> Image.Image:
    """Input + oracle silhouette in white."""
    rgb = blend(denormalize(sample["image"]), sil.numpy().astype(np.int64), np.array([[0, 0, 0], [255, 255, 255]], np.uint8))
    rgb[~sample["valid"].numpy()] = INVALID_RGB
    return Image.fromarray(rgb)


def error_panel(sample: dict, pred: np.ndarray, gt: np.ndarray) -> Image.Image:
    """Dimmed input with TP green, FP red, FN blue for one class; not-valid dark grey."""
    valid = sample["valid"].numpy()
    rgb = (denormalize(sample["image"]).astype(np.float32) * 0.45).round().astype(np.uint8)
    rgb[pred & gt & valid] = TP_RGB
    rgb[pred & ~gt & valid] = FP_RGB
    rgb[~pred & gt & valid] = FN_RGB
    rgb[~valid] = INVALID_RGB
    return Image.fromarray(rgb)


def prob_panel(sample: dict, logits_k: torch.Tensor) -> Image.Image:
    """Sigmoid of one class as grey levels (white = 1); not-valid dark grey."""
    g = (torch.sigmoid(logits_k).numpy() * 255).round().astype(np.uint8)
    rgb = np.repeat(g[..., None], 3, axis=2)
    rgb[~sample["valid"].numpy()] = INVALID_RGB
    return Image.fromarray(rgb)


def row(panels: list[Image.Image], caption: str) -> Image.Image:
    r = Image.new("RGB", (sum(p.width for p in panels) + GAP * (len(panels) - 1), CAPTION + panels[0].height), "white")
    ImageDraw.Draw(r).text((2, 2), caption, fill="black")
    x = 0
    for p in panels:
        r.paste(p, (x, CAPTION))
        x += p.width + GAP
    return r


def stack(parts: list[Image.Image], title: str) -> Image.Image:
    fig = Image.new("RGB", (max(p.width for p in parts), 20 + sum(p.height + GAP for p in parts)), "white")
    ImageDraw.Draw(fig).text((2, 4), title, fill="black")
    y = 20
    for p in parts:
        fig.paste(p, (0, y))
        y += p.height + GAP
    return fig


def error_legend() -> Image.Image:
    leg = Image.new("RGB", (560, 20), "white")
    d = ImageDraw.Draw(leg)
    for i, (name, c) in enumerate([("TP", TP_RGB), ("FP", FP_RGB), ("FN", FN_RGB), ("not valid", INVALID_RGB)]):
        d.rectangle([140 * i + 4, 4, 140 * i + 16, 16], fill=c)
        d.text((140 * i + 22, 4), name, fill="black")
    return leg


def load_heads(train_dir: Path, cfg: dict, seed: int, device: torch.device):
    std = FeatureStandardizer()
    std.load_state_dict(torch.load(train_dir / "standardizer.pt", map_location="cpu", weights_only=True)["state_dict"])
    dec = AffordanceDecoder(cfg["num_affordances"], cfg["decoder_config"]["hidden_dim"])
    dec.load_state_dict(torch.load(train_dir / f"seed{seed}" / "decoder.pt", map_location="cpu", weights_only=True))
    cat = None
    if cfg["num_categories"]:
        cat = CategoryReadout(cfg["num_categories"])
        cat.load_state_dict(torch.load(train_dir / f"seed{seed}" / "category.pt", map_location="cpu", weights_only=True))
        cat = cat.to(device).eval()
    return std.to(device).eval(), dec.to(device).eval(), cat


def main() -> None:
    args = parse_args()
    train_dir = args.train_run if args.train_run.is_absolute() else ROOT / args.train_run
    om_dir = args.objmask_run if args.objmask_run.is_absolute() else ROOT / args.objmask_run
    cfg = json.loads((train_dir / "config.json").read_text())
    om_cfg = json.loads((om_dir / "config.json").read_text())
    assert om_cfg["split"] == "val", "pictures are for val only"
    dataset, umd = cfg["args"]["dataset"], cfg["args"]["dataset"] == "umd"
    assert om_cfg["dataset"] == dataset and (not umd or om_cfg["split_kind"] == cfg["args"]["split_kind"]),         "oracle run is for another dataset / split kind"
    device = get_device(args.device)
    ds = build_dataset(dataset, "val", **({"split_kind": cfg["args"]["split_kind"]} if umd else {}))
    om = np.load(om_dir / "counts.npz")
    assert list(om["ids"]) == ds.ids, "oracle run and dataset crops differ"
    gt_px, groups, names = om["gt_pixels"], np.array([g for g in om["groups"]]), ds.affordance_names

    feats = VGG16Features().to(device)
    std, dec, cat = load_heads(train_dir, cfg, args.decoder_seed, device)
    rng = np.random.default_rng(args.seed)
    tag = f"_umd_{cfg['args']['split_kind']}" if umd else ""
    out = args.out_root / f"decoder_predictions{tag}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    shown: dict[str, list] = {}

    def record(fig: str, i: int, sample: dict, pr: dict) -> None:
        shown.setdefault(fig, []).append({
            "row": i, "id": sample["id"], "group": sample["group"],
            "category": ds.category_names[sample["category"]],
            "category_pred": None if pr["cat_pred"] is None else ds.category_names[pr["cat_pred"]],
            "decoder_counts": {n: pr["dec_counts"][k].tolist() for k, n in enumerate(names)},
            "oracle_counts": {n: pr["oracle_counts"][k].tolist() for k, n in enumerate(names)}})

    # Overview. IIT-AFF: seeded random crops per group. UMD: one seeded frame per val tool.
    if umd:
        tools = np.array([i.split("/")[1] for i in ds.ids])
        overviews = [("tools", [int(rng.choice(np.flatnonzero(tools == tl))) for tl in sorted(set(tools.tolist()))],
                      "one seeded val frame per tool")]
    else:
        overviews = [(g, sorted(rng.choice(np.flatnonzero(groups == g), args.n_per_group, replace=False).tolist()),
                      f"{args.n_per_group} seeded val crops")
                     for g in sorted(set(groups.tolist()))]
    for g, idx, what in overviews:
        rows = []
        for i in idx:
            s = ds[i]
            pr = predict(s, feats, std, dec, cat, device)
            record(f"overview_{g}", i, s, pr)
            present = [n for k, n in enumerate(names) if gt_px[i, k] > 0]
            cat_txt = ds.category_names[s["category"]] + ("" if pr["cat_pred"] is None
                                                          else f" -> pred {ds.category_names[pr['cat_pred']]}")
            ious = ", ".join(f"{n} {iou_f1(pr['dec_counts'][k])[0]:.2f}/{iou_f1(pr['oracle_counts'][k])[0]:.2f}"
                             for k, n in enumerate(names) if gt_px[i, k] > 0)
            cap = f"{s['id']} | {cat_txt} | IoU decoder/oracle per present affordance: {ious}"
            rows.append(row([Image.fromarray(denormalize(s["image"])), target_panel(s, names),
                             decoder_panel(s, pr["logits"], names), silhouette_panel(s, pr["silhouette"])], cap))
        title = (f"{g}: {what} (seed {args.seed}), decoder seed {args.decoder_seed}, t = 0 | "
                 "input | ground truth | decoder | oracle silhouette")
        stack([legend(names)] + rows, title).save(out / f"overview_{g}.png")
        print(f"wrote overview_{g}.png")

    # Per affordance: seeded random crops that contain it, one file per affordance.
    for k, n in enumerate(names):
        rows = []
        idx = sorted(rng.choice(np.flatnonzero(gt_px[:, k] > 0), args.n_per_affordance, replace=False).tolist())
        for i in idx:
            s = ds[i]
            pr = predict(s, feats, std, dec, cat, device)
            record(f"per_affordance_{n}", i, s, pr)
            gt = (s["target"][k] > 0.5).numpy()
            pred = (pr["logits"][k] > 0).numpy()
            iou_d, _ = iou_f1(pr["dec_counts"][k])
            iou_o, _ = iou_f1(pr["oracle_counts"][k])
            share = gt_px[i, k] / max(int(s["valid"].sum()), 1)
            cap = (f"{n} | {s['id']} ({s['group']}) | IoU dec {iou_d:.2f} / oracle {iou_o:.2f} | "
                   f"part = {100 * share:.1f} % of valid crop")
            only_k = {"image": s["image"], "target": s["target"][k:k + 1], "valid": s["valid"]}
            rows.append(row([Image.fromarray(denormalize(s["image"])), target_panel(only_k, (n,)),
                             prob_panel(s, pr["logits"][k]), error_panel(s, pred, gt),
                             error_panel(s, pr["silhouette"].numpy(), gt)], cap))
        title = (f"{n}: {len(idx)} seeded val crops that contain it, decoder seed {args.decoder_seed}, t = 0 | "
                 "input | ground truth | decoder sigmoid | decoder errors | oracle errors")
        stack([error_legend()] + rows, title).save(out / f"per_affordance_{n}.png")
        print(f"wrote per_affordance_{n}.png")

    (out / "crops.json").write_text(json.dumps(shown, indent=1) + "\n")
    config = {"args": {k: repo_relative(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "t": 0, "features": "plain VGG16 (== PVGG16 t = 0)", "split": "val",
              "colors": {"TP": TP_RGB, "FP": FP_RGB, "FN": FN_RGB, "invalid": INVALID_RGB},
              "git_commit": git_commit()}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved to {repo_relative(out)}")


if __name__ == "__main__":
    main()
