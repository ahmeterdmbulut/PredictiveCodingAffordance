"""Build the split files configs/iit_aff_split.json and configs/umd_split.json from the raw labels.

Labels only, no model results (CLAUDE.md "Data decisions", frozen 2026-11-29).
Used by scripts/prepare_datasets.py (write / --check / --cache-only) and by the slow
reproducibility test. The files are built once on the Mac and committed; every other
machine only checks that it would build the same thing.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

from src.datasets import (  # split paths and iit_cache_path live in datasets.py (the loaders need them too)
    IIT_CATEGORIES, IIT_SPLIT_PATH, UMD_SPLIT_PATH, Box, check_class_coverage, clip_box, iit_cache_path, iit_group,
    iit_session, split_lab_sessions,
)

VOLATILE_KEYS = ("created",)  # ignored when comparing a rebuilt split with the committed one

MaskReader = Callable[[str, int, int], np.ndarray]  # (stem, width, height) -> (H, W) uint8


# ---------- file IO ----------

def dump_split_json(data: dict) -> str:
    """JSON text: top-level lists of dicts get one compact item per line (small git diffs), the rest indent=1."""
    parts = []
    for key, value in data.items():
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            text = "[\n" + ",\n".join("  " + json.dumps(v) for v in value) + "\n ]"
        else:
            text = json.dumps(value, indent=1).replace("\n", "\n ")
        parts.append(f" {json.dumps(key)}: {text}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def write_split(path: Path, data: dict) -> None:
    path.write_text(dump_split_json(data), newline="\n")  # LF on Windows too


def same_split(a: dict, b: dict) -> bool:
    """Equal apart from VOLATILE_KEYS (compares parsed JSON, so line endings do not matter)."""
    strip = lambda d: json.loads(json.dumps({k: v for k, v in d.items() if k not in VOLATILE_KEYS}))
    return strip(a) == strip(b)


# ---------- IIT-AFF raw files ----------

def read_iit_list(root: Path, name: str) -> list[str]:
    """Stems in an official split file ('00_00000137.jpg' per line)."""
    return [Path(line.strip()).stem for line in (root / name).read_text().splitlines() if line.strip()]


def read_iit_boxes(root: Path, stem: str) -> list[tuple[int, Box]]:
    """object_labels/<stem>.txt -> [(obj_id, (xmin, ymin, xmax, ymax)), ...], raw (not clipped), file order."""
    rows = [line.split() for line in (root / "object_labels" / f"{stem}.txt").read_text().splitlines() if line.strip()]
    return [(int(r[0]), (int(r[1]), int(r[2]), int(r[3]), int(r[4]))) for r in rows]


def read_iit_text_mask(root: Path, stem: str, width: int, height: int) -> np.ndarray:
    """affordances_labels/<stem>.txt -> (H, W) uint8 affordance ids 0..9 (checked)."""
    text = (root / "affordances_labels" / f"{stem}.txt").read_text()
    n_rows = sum(1 for line in text.splitlines() if line.strip())
    values = np.array(text.split(), dtype=np.int16)
    if n_rows != height or values.size != width * height:
        raise ValueError(f"{stem}: mask has {n_rows} rows / {values.size} values, image is {width} x {height}")
    if values.min() < 0 or values.max() > 9:
        raise ValueError(f"{stem}: mask values outside 0..9")
    return values.reshape(height, width).astype(np.uint8)


def text_reader(root: Path) -> MaskReader:
    return lambda stem, w, h: read_iit_text_mask(root, stem, w, h)


def caching_reader(root: Path, cache_dir: Path) -> MaskReader:
    """Read the PNG cache if present, else parse the text mask and write the PNG (lossless uint8)."""
    def read(stem: str, width: int, height: int) -> np.ndarray:
        path = iit_cache_path(cache_dir, stem)
        if path.exists():
            mask = np.asarray(Image.open(path))
            assert mask.shape == (height, width) and mask.dtype == np.uint8, (stem, mask.shape, mask.dtype)
            return mask
        mask = read_iit_text_mask(root, stem, width, height)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(path)
        return mask
    return read


# ---------- IIT-AFF split ----------

def _iit_image_stats(mask: np.ndarray, boxes: list[Box]) -> tuple[int, int, list[int]]:
    """(labelled pixels, labelled pixels outside every box, labelled pixels inside each box). Boxes clipped."""
    labelled = mask > 0                                                    # (H, W)
    in_any = np.zeros_like(labelled)
    per_box = []
    for x0, y0, x1, y1 in boxes:
        in_any[y0:y1 + 1, x0:x1 + 1] = True
        per_box.append(int(labelled[y0:y1 + 1, x0:x1 + 1].sum()))
    return int(labelled.sum()), int((labelled & ~in_any).sum()), per_box


def build_iit_split(root: Path, cfg: dict, read_mask: MaskReader, progress: bool = True) -> dict:
    """All IIT-AFF crops with drops and the train/val/test assignment (see module docstring)."""
    stems = sorted(p.stem for p in (root / "rgb").glob("*.jpg"))
    train_and_val, official_val, test = (set(read_iit_list(root, n)) for n in ("train_and_val.txt", "val.txt", "test.txt"))
    assert train_and_val | test == set(stems) and not train_and_val & test and official_val <= train_and_val
    official = {s: "test" if s in test else "val" if s in official_val else "train" for s in stems}

    crops, dropped = [], []
    for k, stem in enumerate(stems):
        with Image.open(root / "rgb" / f"{stem}.jpg") as img:
            width, height = img.size                                         # header only
        objects = read_iit_boxes(root, stem)
        boxes = [clip_box(b, width, height) for _, b in objects]
        n_lab, n_out, per_box = _iit_image_stats(read_mask(stem, width, height), boxes)
        image_reasons = []
        if n_lab == 0:
            image_reasons.append("image_no_labels")
        elif n_out / n_lab > cfg["max_outside_share"]:
            image_reasons.append("image_labels_outside_boxes")
        for i, ((obj, _), box, n_in) in enumerate(zip(objects, boxes, per_box)):
            reasons = image_reasons + (["box_no_labels"] if n_in == 0 else [])
            rec = {"stem": stem, "box_index": i, "box": list(box), "category": obj}
            if reasons:
                dropped.append({**rec, "official_split": official[stem], "reasons": reasons})
            else:
                crops.append(rec)
        if progress and (k + 1) % 1000 == 0:
            print(f"  IIT-AFF: {k + 1} / {len(stems)} images")

    # Lab sessions -> val, over lab frames of train_and_val that keep >= 1 crop.
    kept_stems = sorted({c["stem"] for c in crops})
    lab_frames = Counter(iit_session(s) for s in kept_stems if s in train_and_val and iit_group(s) == "lab")
    val_sessions = split_lab_sessions(dict(lab_frames), cfg["iit_val_lab_fraction"], cfg["split_seed"])

    def split_of(stem: str) -> str:
        if stem in test:
            return "test"
        if iit_group(stem) == "imagenet":
            return "val" if stem in official_val else "train"
        return "val" if iit_session(stem) in val_sessions else "train"

    records = []
    for uid, c in enumerate(crops):                                          # crops are sorted by (stem, box_index)
        records.append({"uid": uid, **c, "split": split_of(c["stem"]), "group": iit_group(c["stem"]),
                        "session": iit_session(c["stem"])})
    check_class_coverage([r["category"] for r in records if r["split"] == "val"], len(IIT_CATEGORIES))

    n_val_lab = sum(n for s, n in lab_frames.items() if s in val_sessions)
    return {
        "dataset": "iit_aff",
        "rule": ("Crops = object_labels boxes clipped to the image. Dropped (labels only): images without labelled "
                 "pixels; images with > max_outside_share of labelled pixels outside every clipped box; boxes "
                 "without labelled pixels. test = test.txt. ImageNet photos keep val.txt; lab frames of "
                 "train_and_val.txt go to val by whole session: sorted sessions, "
                 "numpy.random.default_rng(split_seed).permutation, add until >= iit_val_lab_fraction of the kept "
                 "lab frames. Every object class must be present in the whole val split."),
        "config": {k: cfg[k] for k in ("max_outside_share", "iit_val_lab_fraction", "split_seed")},
        "created": datetime.now().isoformat(timespec="seconds"),
        "category_names": list(IIT_CATEGORIES),
        "val_sessions": sorted(val_sessions),
        "train_sessions": sorted(set(lab_frames) - val_sessions),
        "lab_val_frame_share": round(n_val_lab / sum(lab_frames.values()), 4),
        "counts": iit_counts(records, dropped),
        "dropped": dropped,
        "records": records,
    }


def iit_counts(records: list[dict], dropped: list[dict]) -> dict:
    """Images / crops per split and group, crops per class, lab-val crops per class, drops per reason."""
    counts: dict = {}
    for split in ("train", "val", "test"):
        rs = [r for r in records if r["split"] == split]
        counts[split] = {
            "images": len({r["stem"] for r in rs}), "crops": len(rs),
            "by_group": {g: {"images": len({r["stem"] for r in rs if r["group"] == g}),
                             "crops": sum(r["group"] == g for r in rs)} for g in ("imagenet", "lab")},
            "crops_by_class": {name: sum(r["category"] == c for r in rs) for c, name in enumerate(IIT_CATEGORIES)},
        }
    lab_val = [r for r in records if r["split"] == "val" and r["group"] == "lab"]
    counts["lab_val_crops_by_class"] = {name: sum(r["category"] == c for r in lab_val)
                                        for c, name in enumerate(IIT_CATEGORIES)}
    counts["dropped"] = {
        "images_no_labels": len({d["stem"] for d in dropped if "image_no_labels" in d["reasons"]}),
        "images_labels_outside_boxes": len({d["stem"] for d in dropped if "image_labels_outside_boxes" in d["reasons"]}),
        "boxes_no_labels": sum("box_no_labels" in d["reasons"] for d in dropped),
        "boxes_total": len(dropped),
        "boxes_by_official_split": dict(sorted(Counter(d["official_split"] for d in dropped).items())),
    }
    return counts


# ---------- UMD ----------

_UMD_LABEL = re.compile(r"_(\d{8})_label\.mat$")


def read_umd_list(root: Path, name: str) -> dict[str, int]:
    """'<number> <tool>' per line -> {tool: number}."""
    lines = (root / name).read_text().splitlines()
    return {tool: int(num) for num, tool in (line.split() for line in lines if line.strip())}


def umd_gt_type(path: Path) -> str:
    """'manual' or 'automatic'; reads only that variable of a *_label.mat file."""
    return str(loadmat(path, variable_names=["gt_type"])["gt_type"][0])


def umd_val_tools(train_tools: list[str], category_of: dict[str, int], seed: int) -> tuple[list[str], list[int]]:
    """1 val tool per category that has >= 2 train tools (seeded); returns (val tools, categories without val)."""
    by_cat: dict[int, list[str]] = defaultdict(list)
    for tool in sorted(train_tools):
        by_cat[category_of[tool]].append(tool)
    rng = np.random.default_rng(seed)
    val, without = [], []
    for cat in sorted(by_cat):
        tools = by_cat[cat]
        if len(tools) >= 2:
            val.append(tools[int(rng.integers(len(tools)))])
        else:
            without.append(cat)
    return sorted(val), without


def build_umd_split(root: Path, cfg: dict, progress: bool = True) -> dict:
    """Manual (human-labelled) frames of UMD tools; category and novel splits with val tools."""
    cat_ids = read_umd_list(root, "tool_categories.txt")                     # tool -> 1..17
    names: dict[int, str] = {}
    for tool, cid in cat_ids.items():
        assert names.setdefault(cid - 1, tool.rsplit("_", 1)[0]) == tool.rsplit("_", 1)[0], tool
    category_of = {tool: cid - 1 for tool, cid in cat_ids.items()}
    tools_dir = root / "tools"
    assert sorted(p.name for p in tools_dir.iterdir() if p.is_dir()) == sorted(cat_ids)

    records, n_auto = [], 0
    for k, tool in enumerate(sorted(cat_ids)):
        for path in sorted((tools_dir / tool).glob("*_label.mat")):
            if umd_gt_type(path) == "manual":
                records.append({"uid": len(records), "tool": tool, "frame": int(_UMD_LABEL.search(path.name).group(1)),
                                "category": category_of[tool]})
            else:
                n_auto += 1
        if progress and (k + 1) % 25 == 0:
            print(f"  UMD: {k + 1} / {len(cat_ids)} tools")

    splits, without_val = {}, {}
    for kind, file in (("category", "category_split.txt"), ("novel", "novel_split.txt")):
        side = read_umd_list(root, file)
        train = sorted(t for t, v in side.items() if v == 1)
        val, without = umd_val_tools(train, category_of, cfg["split_seed"])
        splits[kind] = {"train": sorted(set(train) - set(val)), "val": val,
                        "test": sorted(t for t, v in side.items() if v == 2)}
        without_val[kind] = [names[c] for c in without]

    return {
        "dataset": "umd_tools",
        "rule": ("Frames with gt_type == 'manual' only (label.mat). Side 1 of category_split.txt / novel_split.txt "
                 "= train (assumption), side 2 = test. Val = 1 tool per category from the train side where it has "
                 ">= 2 tools: sorted categories and tools, numpy.random.default_rng(split_seed).integers. "
                 "Categories without a val tool are expected (single train tool), not an error."),
        "config": {"split_seed": cfg["split_seed"]},
        "created": datetime.now().isoformat(timespec="seconds"),
        "category_names": [names[c] for c in sorted(names)],
        "frames_manual": len(records), "frames_automatic": n_auto,
        "splits": splits,
        "categories_without_val": without_val,
        "counts": umd_counts(records, splits),
        "records": records,
    }


def umd_counts(records: list[dict], splits: dict) -> dict:
    """Tools / frames / categories per split kind and split."""
    frames = Counter(r["tool"] for r in records)
    category_of = {r["tool"]: r["category"] for r in records}
    return {kind: {split: {"tools": len(tools), "frames": sum(frames[t] for t in tools),
                           "categories": len({category_of[t] for t in tools})}
                   for split, tools in parts.items()}
            for kind, parts in splits.items()}
