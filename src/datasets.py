"""Dataset-agnostic loading for IIT-AFF and UMD Part Affordance: object crops -> 224 x 224.

Data decisions: CLAUDE.md "Data decisions" (frozen 2026-11-29) and
notebooks/01_data_inspection.ipynb section G. Numbers live in configs/datasets.json,
paths in configs/paths.json (repo-relative, same on Mac and Windows).

Geometry of one sample:
  box (inclusive) -> clip -> + margin per axis -> clip -> crop
  -> resize so the long side is 224 (image bilinear antialias as in Predify's Resize,
     mask nearest) -> ImageNet Normalize -> pad to 224 x 224 (image 0, mask ignore).
Resizing before padding gives the same geometry as "pad to square, then resize",
but the pad is exactly 0 after Normalize and never blends into the object border.

Pure helpers first, then the Dataset classes (IITAffDataset, UMDDataset, build_dataset).
Split files are built by scripts/prepare_datasets.py (src/dataset_splits.py).
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.load_predify import IMAGENET_MEAN, IMAGENET_STD, ROOT

PATHS_CONFIG = ROOT / "configs" / "paths.json"
DATA_CONFIG = ROOT / "configs" / "datasets.json"
IIT_SPLIT_PATH = ROOT / "configs" / "iit_aff_split.json"
UMD_SPLIT_PATH = ROOT / "configs" / "umd_split.json"

Box = tuple[int, int, int, int]  # (x0, y0, x1, y1), inclusive pixel coordinates

# Channel k-1 of the target = label id k (id 0 = background has no channel).
IIT_AFFORDANCES = ("contain", "cut", "display", "engine", "grasp", "hit", "pound", "support", "w-grasp")
IIT_CATEGORIES = ("bowl", "tvm", "pan", "hammer", "knife", "cup", "drill", "racket", "spatula", "bottle")
UMD_AFFORDANCES = ("grasp", "cut", "scoop", "contain", "pound", "support", "wrap-grasp")

_IIT_IMAGENET = re.compile(r"ILSVRC\d{4}_[a-z]+_\d+|n\d{8}_\d+")  # ILSVRC2014_train_00011530, n03624134_8945
_IIT_LAB = re.compile(r"(\d{2}|img\d+)_\d+")                      # 14_00000179, img5_00000089


def load_paths(path: Path = PATHS_CONFIG) -> dict[str, Path]:
    """configs/paths.json -> absolute paths. JSON holds '/'-separated paths relative to the repo root."""
    return {key: ROOT / Path(rel) for key, rel in json.loads(path.read_text()).items()}


def load_data_config(path: Path = DATA_CONFIG) -> dict:
    """configs/datasets.json as a dict (image_size, margin, ignore_index, ...)."""
    return json.loads(path.read_text())


def iit_cache_path(cache_dir: Path, stem: str) -> Path:
    """IIT-AFF mask as lossless uint8 PNG (built by scripts/prepare_datasets.py)."""
    return cache_dir / "iit_aff_masks" / f"{stem}.png"


def iit_group(stem: str) -> str:
    """'imagenet' (ILSVRC* or n########_*) or 'lab' (NN_* or imgNN_*) from the IIT-AFF file name."""
    if _IIT_IMAGENET.fullmatch(stem):
        return "imagenet"
    if _IIT_LAB.fullmatch(stem):
        return "lab"
    raise ValueError(f"unknown IIT-AFF file name pattern: {stem}")


def iit_session(stem: str) -> str | None:
    """Recording session of a lab frame ('14_00000179' -> '14', 'img5_00000089' -> 'img5'); None for ImageNet."""
    return stem.split("_")[0] if iit_group(stem) == "lab" else None


def clip_box(box: Box, width: int, height: int) -> Box:
    """Clip an inclusive box to the image [0, width-1] x [0, height-1]; fails if nothing is left."""
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, width - 1), min(y1, height - 1)
    if x0 > x1 or y0 > y1:
        raise ValueError(f"box {box} lies outside the {width} x {height} image")
    return x0, y0, x1, y1


def expand_box(box: Box, width: int, height: int, margin: float) -> Box:
    """Clip, add margin * box width (left and right) and margin * box height (top and bottom), clip again.

    The margin in pixels uses Python round(), i.e. round-half-to-even (0.5 -> 0, 1.5 -> 2, 2.5 -> 2).
    """
    x0, y0, x1, y1 = clip_box(box, width, height)
    mx = round(margin * (x1 - x0 + 1))
    my = round(margin * (y1 - y0 + 1))
    return clip_box((x0 - mx, y0 - my, x1 + mx, y1 + my), width, height)


def mask_bbox(label: np.ndarray) -> Box | None:
    """Tight inclusive box around the labelled pixels (label > 0) of an (H, W) map; None if there are none."""
    ys, xs = np.nonzero(label > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def fit_geometry(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    """Resize (width, height) so the long side is `size`, keeping the aspect ratio, then center it.

    Returns (new_w, new_h, pad_left, pad_top). The odd padding pixel goes right / bottom.
    """
    if width >= height:
        new_w, new_h = size, max(1, round(height * size / width))
    else:
        new_w, new_h = max(1, round(width * size / height)), size
    return new_w, new_h, (size - new_w) // 2, (size - new_h) // 2


def crop_resize_pad(img: Image.Image, label: np.ndarray, box: Box, size: int,
                    ignore: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop the box, resize (long side = size), normalize, pad to size x size.

    img: PIL RGB, label: (H, W) uint8 label ids (ignore already set), box: inclusive, inside the image.
    Returns image (3, size, size) float32 (pad = 0), label (size, size) int64 (pad = ignore),
    valid (size, size) bool (False on pad and ignore pixels).
    """
    assert label.shape == (img.height, img.width), (label.shape, img.size)
    x0, y0, x1, y1 = box
    crop_img = img.crop((x0, y0, x1 + 1, y1 + 1))                     # PIL: right / lower edge exclusive
    new_w, new_h, left, top = fit_geometry(crop_img.width, crop_img.height, size)
    small_img = TF.resize(crop_img, [new_h, new_w], interpolation=InterpolationMode.BILINEAR, antialias=True)
    x = TF.normalize(TF.to_tensor(small_img), IMAGENET_MEAN, IMAGENET_STD)  # (3, new_h, new_w)

    image = torch.zeros(3, size, size)
    image[:, top:top + new_h, left:left + new_w] = x
    lab = crop_resize_pad_map(label, box, size, ignore)
    return image, lab, lab != ignore


def content_mask(box: Box, size: int) -> torch.Tensor:
    """(size, size) bool: True on the resized crop, False on padding (same geometry as crop_resize_pad).

    Unlike `valid`, ignore pixels inside the crop are content (real image pixels)."""
    x0, y0, x1, y1 = box
    new_w, new_h, left, top = fit_geometry(x1 - x0 + 1, y1 - y0 + 1, size)
    out = torch.zeros(size, size, dtype=torch.bool)
    out[top:top + new_h, left:left + new_w] = True
    return out


def crop_resize_pad_map(m: np.ndarray, box: Box, size: int, fill: int) -> torch.Tensor:
    """Same geometry as crop_resize_pad for an (H, W) uint8 map (labels, ranks): nearest, pad = fill.

    Returns (size, size) int64. Uses PIL like the image resize, so both share the pixel-centre convention.
    """
    assert m.dtype == np.uint8 and m.ndim == 2, (m.dtype, m.shape)
    x0, y0, x1, y1 = box
    crop = Image.fromarray(m[y0:y1 + 1, x0:x1 + 1])                    # (h, w) uint8, mode "L"
    new_w, new_h, left, top = fit_geometry(crop.width, crop.height, size)
    small = np.asarray(crop.resize((new_w, new_h), Image.NEAREST)).astype(np.int64)  # (new_h, new_w)
    out = torch.full((size, size), fill, dtype=torch.int64)
    out[top:top + new_h, left:left + new_w] = torch.from_numpy(small)
    return out


def to_multilabel(label: torch.Tensor, num_classes: int, ignore: int) -> torch.Tensor:
    """(S, S) label ids -> (K, S, S) float32 {0, 1}: channel k-1 = (label == k).

    Background (0) and ignore pixels are 0 in every channel; the loss / metrics use `valid`.
    """
    allowed = torch.tensor([*range(num_classes + 1), ignore])
    assert torch.isin(label, allowed).all(), f"label ids outside 0..{num_classes} and {ignore}"
    ids = torch.arange(1, num_classes + 1).view(num_classes, 1, 1)  # (K, 1, 1)
    return (label.unsqueeze(0) == ids).float()


def split_lab_sessions(frames_by_session: dict[str, int], fraction: float, seed: int) -> set[str]:
    """Choose val sessions: seeded permutation of the sorted names, add until >= fraction of all frames.

    Only chooses sessions; class coverage is checked separately (check_class_coverage).
    """
    names = sorted(frames_by_session)
    total = sum(frames_by_session.values())
    val: set[str] = set()
    n_val = 0
    for i in np.random.default_rng(seed).permutation(len(names)):
        if n_val >= fraction * total:
            break
        val.add(names[i])
        n_val += frames_by_session[names[i]]
    return val


def check_class_coverage(categories: Iterable[int], n_classes: int) -> None:
    """Raise if any class 0..n_classes-1 is missing (used on the whole IIT-AFF val split)."""
    missing = sorted(set(range(n_classes)) - set(categories))
    if missing:
        raise ValueError(f"classes missing from the split: {missing}")


# ---------- Dataset classes ----------

class AffordanceDataset(Dataset):
    """Shared __getitem__: subclasses only say how to load the raw image, label map and crop box.

    One sample (dict; the default collate stacks it):
      image    (3, S, S) float32  normalized, pad = 0
      target   (K, S, S) float32  {0, 1}, channel k-1 = affordance id k (background excluded)
      valid    (S, S)    bool     False on padding and ignore pixels
      content  (S, S)    bool     False on padding only (degradations act here, CLAUDE.md)
      category int              object class id (index into category_names)
      uid      int              unique within the dataset, stable (< degrade.SEED_STRIDE)
      id       str              "iit/<stem>/box<i>" or "umd/<tool>/<frame:08d>"
      group    str              "imagenet" | "lab" | "umd"
    No randomness inside: the same index gives the same sample on every machine and worker.
    """
    affordance_names: tuple[str, ...] = ()
    category_names: tuple[str, ...] = ()

    def __init__(self, records: list[dict], cfg: dict | None = None, paths: dict[str, Path] | None = None) -> None:
        self.records = records
        self.cfg = cfg or load_data_config()
        self.paths = paths or load_paths()
        self.size, self.ignore = self.cfg["image_size"], self.cfg["ignore_index"]
        self.ids = [self.sample_id(r) for r in records]

    @property
    def num_affordances(self) -> int:
        return len(self.affordance_names)

    def __len__(self) -> int:
        return len(self.records)

    def sample_id(self, record: dict) -> str:
        raise NotImplementedError

    def load_raw(self, index: int) -> tuple[Image.Image, np.ndarray, Box]:
        """(PIL RGB image, (H, W) uint8 label ids with ignore set, inclusive crop box incl. margin)."""
        raise NotImplementedError

    def extras(self, index: int, box: Box) -> dict:
        """Extra sample fields (UMD ranks); none by default."""
        return {}

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        img, label, box = self.load_raw(index)
        image, lab, valid = crop_resize_pad(img, label, box, self.size, self.ignore)
        return {
            "image": image,                                                          # (3, S, S)
            "target": to_multilabel(lab, self.num_affordances, self.ignore),         # (K, S, S)
            "valid": valid,                                                          # (S, S)
            "content": content_mask(box, self.size),                                 # (S, S)
            "category": int(record["category"]),
            "uid": int(record["uid"]),
            "id": self.ids[index],
            "group": record.get("group", "umd"),
            **self.extras(index, box),
        }


class IITAffDataset(AffordanceDataset):
    """IIT-AFF object crops: box from the split file + margin; mask from the PNG cache."""
    affordance_names = IIT_AFFORDANCES
    category_names = IIT_CATEGORIES

    def __init__(self, split: str, **kw) -> None:
        assert split in ("train", "val", "test"), split
        data = json.loads(IIT_SPLIT_PATH.read_text())
        assert tuple(data["category_names"]) == IIT_CATEGORIES
        super().__init__([r for r in data["records"] if r["split"] == split], **kw)
        self.split = split
        self.root = self.paths["iit_aff"]

    def sample_id(self, record: dict) -> str:
        return f"iit/{record['stem']}/box{record['box_index']}"

    def load_raw(self, index: int) -> tuple[Image.Image, np.ndarray, Box]:
        r = self.records[index]
        with Image.open(self.root / "rgb" / f"{r['stem']}.jpg") as f:
            img = f.convert("RGB")
        path = iit_cache_path(self.paths["cache"], r["stem"])
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run python scripts/prepare_datasets.py --cache-only")
        label = np.asarray(Image.open(path))                                         # (H, W) uint8, ids 0..9
        assert label.shape == (img.height, img.width), (r["stem"], label.shape, img.size)
        box = expand_box(tuple(r["box"]), img.width, img.height, self.cfg["margin"])
        return img, label, box


class UMDDataset(AffordanceDataset):
    """UMD tools, manual frames only. Box = tight box around the labelled pixels + margin.

    split_kind "category" (main) or "novel" (affordance only: the category read-out is not run there,
    but the category id is still returned). return_rank=True adds
      rank (7, S, S) uint8: rank of each affordance from label_rank.mat (1 = most likely, 2 / 3 = secondary,
                            9 = not applicable (inferred, notebook E), 0 = background / pad),
    for the later rank analysis only; the main pipeline uses label.mat (CLAUDE.md).
    """
    affordance_names = UMD_AFFORDANCES

    def __init__(self, split_kind: str, split: str, return_rank: bool = False, **kw) -> None:
        assert split_kind in ("category", "novel") and split in ("train", "val", "test"), (split_kind, split)
        data = json.loads(UMD_SPLIT_PATH.read_text())
        self.category_names = tuple(data["category_names"])
        tools = set(data["splits"][split_kind][split])
        super().__init__([r for r in data["records"] if r["tool"] in tools], **kw)
        self.split_kind, self.split, self.return_rank = split_kind, split, return_rank
        self.tools_dir = self.paths["umd_tools"] / "tools"

    def sample_id(self, record: dict) -> str:
        return f"umd/{record['tool']}/{record['frame']:08d}"

    def _file(self, index: int, kind: str) -> Path:
        r = self.records[index]
        return self.tools_dir / r["tool"] / f"{r['tool']}_{r['frame']:08d}_{kind}"

    def load_raw(self, index: int) -> tuple[Image.Image, np.ndarray, Box]:
        with Image.open(self._file(index, "rgb.jpg")) as f:
            img = f.convert("RGB")
        raw = loadmat(self._file(index, "label.mat"), variable_names=["gt_label"])["gt_label"].astype(np.int64)
        box = mask_bbox(raw)                                                         # label > 0, so -1 is not part of it
        assert box is not None, self.ids[index]                                      # manual frames are never empty
        label = np.where(raw == -1, self.ignore, raw)                                # -1 (clutter only) -> ignore
        assert label.min() >= 0 and label.max() <= self.ignore, self.ids[index]
        box = expand_box(box, img.width, img.height, self.cfg["margin"])
        return img, label.astype(np.uint8), box

    def extras(self, index: int, box: Box) -> dict:
        if not self.return_rank:
            return {}
        rank = loadmat(self._file(index, "label_rank.mat"), variable_names=["gt_label"])["gt_label"]  # (H, W, 7) uint8
        assert rank.dtype == np.uint8 and rank.shape[2] == self.num_affordances, (rank.dtype, rank.shape)
        maps = [crop_resize_pad_map(np.ascontiguousarray(rank[:, :, k]), box, self.size, 0)
                for k in range(self.num_affordances)]
        return {"rank": torch.stack(maps).to(torch.uint8)}                           # (7, S, S)


def build_dataset(name: str, split: str, **kw) -> AffordanceDataset:
    """'iit_aff' -> IITAffDataset(split); 'umd' -> UMDDataset(split_kind (default 'category'), split, return_rank)."""
    if name == "iit_aff":
        return IITAffDataset(split, **kw)
    if name == "umd":
        return UMDDataset(kw.pop("split_kind", "category"), split, **kw)
    raise ValueError(f"unknown dataset {name!r}: use 'iit_aff' or 'umd'")
