"""Seeded val crops under every degradation and severity, for checking by eye (PIL only, CPU).

  python scripts/plot_degradations.py --dataset iit_aff
  python scripts/plot_degradations.py --dataset umd --params configs/degradations.json

Without --params the columns use PREVIEW values (spread over the calibration grids, not calibrated);
with --params they use the 4 proposed / frozen severities of that file. Crops are drawn with a fixed
seed from the val split (no cherry-picking).

Output results/degrade_examples_<dataset>[_<split kind>]_<timestamp>/:
  <kind>.png    one row per crop: clean | severity 1..4 (caption: parameter; occlusion: actual coverage)
  config.json   crops, parameters, source
Check: degradation only inside the crop (padding = flat grey), blur without a grey rim at the crop
edge, occlusion masks nested (every patch of s1 is still there in s2..s4).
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
from scripts.plot_dataset_overlays import denormalize, git_commit, repo_relative  # noqa: E402
from src.datasets import build_dataset  # noqa: E402
from src.degrade import KINDS, degrade, occlusion_masks, occlusion_ranks  # noqa: E402

PREVIEW = {"gaussian_noise": [0.25, 0.5, 1.0, 1.5], "gaussian_blur": [1.0, 2.0, 4.0, 8.0],
           "occlusion": [0.1, 0.25, 0.5, 0.75]}
CAPTION, GAP = 16, 6


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["iit_aff", "umd"], required=True)
    p.add_argument("--split-kind", default="category", help="UMD only")
    p.add_argument("--params", type=Path, default=None, help="proposed.json / degradations.json section")
    p.add_argument("--n-crops", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def load_params(path: Path | None, dataset: str) -> tuple[dict[str, list[float]], str]:
    """{kind: [s1..s4]} from a proposed.json ('severities'), configs/degradations.json ({dataset: ...})
    or PREVIEW."""
    if path is None:
        return PREVIEW, "preview (not calibrated)"
    data = json.loads(path.read_text())
    sev = data["severities"] if "severities" in data else data[dataset]["severities"]
    return {k: sev[k] for k in KINDS if k in sev}, repo_relative(path)


def row_panels(sample: dict, kind: str, values: list[float]) -> list[tuple[np.ndarray, str]]:
    """Clean + one panel per severity -> [(rgb (S, S, 3) uint8, caption)]."""
    x, content, uid = sample["image"][None], sample["content"][None], [sample["uid"]]
    out = [(denormalize(sample["image"]), "clean")]
    rank = occlusion_ranks(content, uid) if kind == "occlusion" else None
    for s, v in enumerate(values, start=1):
        y, _ = degrade(x, content, uid, kind, v, rank=rank)
        cap = f"s{s}: {v:g}"
        if kind == "occlusion":
            cap += f" ({occlusion_masks(rank, v)[1][0].item():.2f})"
        out.append((denormalize(y[0]), cap))
    return out


def grid_image(rows: list[list[tuple[np.ndarray, str]]], titles: list[str]) -> Image.Image:
    """Rows of equal-size panels with captions under each panel and a row title on the left panel."""
    s = rows[0][0][0].shape[0]
    n_col = len(rows[0])
    img = Image.new("RGB", (n_col * (s + GAP), len(rows) * (s + CAPTION + GAP)), "white")
    draw = ImageDraw.Draw(img)
    for r, (row, title) in enumerate(zip(rows, titles)):
        y = r * (s + CAPTION + GAP)
        for c, (rgb, cap) in enumerate(row):
            x = c * (s + GAP)
            img.paste(Image.fromarray(rgb), (x, y))
            draw.text((x + 2, y + s + 2), title if c == 0 else cap, fill="black")
    return img


def main() -> None:
    args = parse_args()
    kw = {"split_kind": args.split_kind} if args.dataset == "umd" else {}
    ds = build_dataset(args.dataset, "val", **kw)
    params, source = load_params(args.params, args.dataset)
    idx = sorted(np.random.default_rng(args.seed).choice(len(ds), size=min(args.n_crops, len(ds)), replace=False).tolist())
    samples = [ds[i] for i in idx]
    kind_tag = f"_{args.split_kind}" if args.dataset == "umd" else ""
    out = args.out_root / f"degrade_examples_{args.dataset}{kind_tag}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    titles = [f"{s['id']}" for s in samples]
    for kind, values in params.items():
        rows = [row_panels(s, kind, values) for s in samples]
        grid_image(rows, titles).save(out / f"{kind}.png")
    (out / "config.json").write_text(json.dumps({
        "dataset": args.dataset, "split": "val", **kw, "seed": args.seed, "rows": idx,
        "ids": [s["id"] for s in samples], "params": params, "params_source": source,
        "git_commit": git_commit()}, indent=2) + "\n")
    print(f"Saved to {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
