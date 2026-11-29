"""Overlay figures for checking src/datasets.py by eye (PIL only).

  python scripts/plot_dataset_overlays.py                       # 8 seeded samples per figure
  python scripts/plot_dataset_overlays.py --splits val --n 4

One PNG per (dataset, split kind, split): iit_aff_<split>.png, umd_category_<split>.png, umd_novel_<split>.png.
Each row is one sample:
  1. whole frame: raw label overlay + crop box incl. margin (white)
  2. the 224 x 224 model input, de-normalized (padding shows as ImageNet-mean grey)
  3. input + target overlay; pixels with valid == False (padding, ignore) dark grey
Writes results/dataset_overlays_<timestamp>/{config.json, *.png}.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import AffordanceDataset, build_dataset
from src.load_predify import IMAGENET_MEAN, IMAGENET_STD, ROOT

# Same colours as notebooks/01_data_inspection.ipynb (IIT 'w-grasp' = UMD 'wrap-grasp').
AFF_COLORS = {"grasp": (230, 25, 75), "wrap-grasp": (245, 130, 48), "cut": (255, 225, 25),
              "contain": (60, 180, 75), "pound": (0, 130, 200), "support": (145, 30, 180),
              "scoop": (70, 240, 240), "display": (240, 50, 230), "engine": (170, 110, 40),
              "hit": (0, 0, 128)}
INVALID_RGB = (40, 40, 40)
ALPHA = 0.55
PANEL = 224                      # panel height in pixels
CAPTION = 16                     # caption strip above each row
GAP = 8

FIGURES = {                      # file prefix -> build_dataset kwargs (without split)
    "iit_aff": {"name": "iit_aff"},
    "umd_category": {"name": "umd", "split_kind": "category"},
    "umd_novel": {"name": "umd", "split_kind": "novel"},
}


def color_lut(names: tuple[str, ...]) -> np.ndarray:
    """(K + 1, 3) uint8: row k = colour of label id k (row 0 = background, black, never drawn)."""
    lut = np.zeros((len(names) + 1, 3), dtype=np.uint8)
    for k, name in enumerate(names, start=1):
        lut[k] = AFF_COLORS["wrap-grasp" if name == "w-grasp" else name]
    return lut


def blend(rgb: np.ndarray, ids: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """rgb (H, W, 3) uint8, ids (H, W) label ids -> colours blended with ALPHA where ids > 0."""
    out = rgb.astype(np.float32)
    color = lut[np.clip(ids, 0, len(lut) - 1)].astype(np.float32)                  # (H, W, 3)
    out = np.where((ids > 0)[..., None], (1 - ALPHA) * out + ALPHA * color, out)
    return out.round().astype(np.uint8)


def denormalize(image: torch.Tensor) -> np.ndarray:
    """(3, S, S) normalized -> (S, S, 3) uint8."""
    mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return ((image * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()


def target_ids(target: torch.Tensor) -> np.ndarray:
    """(K, S, S) one-hot -> (S, S) label ids (0 = no affordance)."""
    return np.where(target.any(0).numpy(), target.argmax(0).numpy() + 1, 0)


def target_panel(sample: dict, names: tuple[str, ...]) -> Image.Image:
    """Panel 3: de-normalized input + target overlay, invalid pixels INVALID_RGB."""
    rgb = blend(denormalize(sample["image"]), target_ids(sample["target"]), color_lut(names))
    rgb[~sample["valid"].numpy()] = INVALID_RGB
    return Image.fromarray(rgb)


def frame_panel(ds: AffordanceDataset, index: int) -> Image.Image:
    """Panel 1: whole frame with the raw label overlay and the crop box, scaled to height PANEL."""
    img, label, (x0, y0, x1, y1) = ds.load_raw(index)
    ids = np.where(label == ds.ignore, 0, label)
    frame = Image.fromarray(blend(np.asarray(img), ids, color_lut(ds.affordance_names)))
    s = PANEL / frame.height
    frame = frame.resize((round(frame.width * s), PANEL), Image.BILINEAR)
    ImageDraw.Draw(frame).rectangle([x0 * s, y0 * s, (x1 + 1) * s - 1, (y1 + 1) * s - 1], outline="white", width=2)
    return frame


def render_row(ds: AffordanceDataset, index: int) -> Image.Image:
    sample = ds[index]
    panels = [frame_panel(ds, index), Image.fromarray(denormalize(sample["image"])), target_panel(sample, ds.affordance_names)]
    present = [n for k, n in enumerate(ds.affordance_names) if sample["target"][k].any()]
    caption = (f"{sample['id']}  |  {ds.category_names[sample['category']]}  |  "
               f"valid {sample['valid'].float().mean():.2f}  |  {', '.join(present)}")
    row = Image.new("RGB", (sum(p.width for p in panels) + GAP * (len(panels) - 1), CAPTION + PANEL), "white")
    ImageDraw.Draw(row).text((2, 2), caption, fill="black")
    x = 0
    for p in panels:
        row.paste(p, (x, CAPTION))
        x += p.width + GAP
    return row


def legend(names: tuple[str, ...]) -> Image.Image:
    leg = Image.new("RGB", (130 * len(names) + 130, 20), "white")
    draw = ImageDraw.Draw(leg)
    lut = color_lut(names)
    for k, name in enumerate(names, start=1):
        draw.rectangle([130 * (k - 1) + 4, 4, 130 * (k - 1) + 16, 16], fill=tuple(int(c) for c in lut[k]))
        draw.text((130 * (k - 1) + 22, 4), name, fill="black")
    draw.rectangle([130 * len(names) + 4, 4, 130 * len(names) + 16, 16], fill=INVALID_RGB)
    draw.text((130 * len(names) + 22, 4), "not valid", fill="black")
    return leg


def render_figure(ds: AffordanceDataset, indices: list[int], title: str) -> Image.Image:
    """Title + legend + one row per index, stacked vertically."""
    parts = [legend(ds.affordance_names)] + [render_row(ds, i) for i in indices]
    width = max(p.width for p in parts)
    fig = Image.new("RGB", (width, 20 + sum(p.height + GAP for p in parts)), "white")
    ImageDraw.Draw(fig).text((2, 4), title, fill="black")
    y = 20
    for p in parts:
        fig.paste(p, (0, y))
        y += p.height + GAP
    return fig


def pick(n_total: int, n: int, seed: int) -> list[int]:
    """n seeded indices (sorted), without replacement."""
    return sorted(int(i) for i in np.random.default_rng(seed).choice(n_total, min(n, n_total), replace=False))


def repo_relative(path: Path) -> str:
    """'results' instead of '/Users/<name>/.../results' (no personal paths in committed configs)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:                           # outside the repo (e.g. pytest's tmp_path)
        return str(path)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", nargs="+", default=list(FIGURES), choices=list(FIGURES))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=8, help="samples per figure")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-root", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)

    out_dir = args.out_root / f"dataset_overlays_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True)
    samples = {}
    for prefix in args.figures:
        for split in args.splits:
            ds = build_dataset(split=split, **FIGURES[prefix])
            indices = pick(len(ds), args.n, args.seed)
            name = f"{prefix}_{split}"
            render_figure(ds, indices, f"{name}: {len(indices)} of {len(ds)} samples, seed {args.seed}").save(out_dir / f"{name}.png")
            samples[name] = [ds.ids[i] for i in indices]
            print(f"wrote {name}.png")
    config = {**{k: repo_relative(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "panels": "frame + raw labels + crop box | 224 input | input + target, not-valid dark grey",
              "alpha": ALPHA, "colors": AFF_COLORS, "samples": samples,
              "git_commit": git_commit(), "platform": platform.platform()}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved to {repo_relative(out_dir)}")
    return out_dir


if __name__ == "__main__":
    main()
