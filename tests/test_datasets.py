"""src/datasets.py: pure helpers on hand-made inputs, then the Dataset classes on a few real samples."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from src.datasets import (
    IIT_SPLIT_PATH, UMD_SPLIT_PATH, IITAffDataset, UMDDataset, build_dataset, check_class_coverage, content_mask, crop_resize_pad, expand_box, fit_geometry,
    iit_group, iit_session, load_data_config, load_paths, mask_bbox, split_lab_sessions, to_multilabel,
)
from src.load_predify import ROOT


# ---------- configs ----------

def test_paths_are_repo_relative() -> None:
    paths = load_paths()
    assert set(paths) == {"iit_aff", "umd_tools", "umd_clutter", "cache"}
    assert all(p.is_relative_to(ROOT) for p in paths.values())


def test_data_config_matches_frozen_decisions() -> None:
    cfg = load_data_config()
    assert (cfg["image_size"], cfg["margin"], cfg["ignore_index"]) == (224, 0.10, 255)
    assert (cfg["max_outside_share"], cfg["iit_val_lab_fraction"], cfg["split_seed"]) == (0.25, 0.28, 0)


# ---------- IIT-AFF file names ----------

@pytest.mark.parametrize("stem, group, session", [
    ("ILSVRC2014_train_00011530", "imagenet", None),
    ("n03624134_8945", "imagenet", None),
    ("14_00000179", "lab", "14"),
    ("img5_00000089", "lab", "img5"),
])
def test_iit_group_and_session(stem: str, group: str, session: str | None) -> None:
    assert iit_group(stem) == group
    assert iit_session(stem) == session


def test_iit_group_unknown_name() -> None:
    with pytest.raises(ValueError):
        iit_group("banana")


# ---------- boxes ----------

def test_expand_box_hand_example() -> None:
    # w = 20, h = 40 -> margin 2 px left/right, 4 px top/bottom
    assert expand_box((10, 20, 29, 59), 100, 100, 0.1) == (8, 16, 31, 63)


def test_expand_box_clips_before_and_after() -> None:
    assert expand_box((0, 0, 99, 99), 100, 100, 0.1) == (0, 0, 99, 99)
    # clip -> (0, 3, 99, 50): w = 100, h = 48 -> mx = 10, my = round(4.8) = 5
    # -> (-10, -2, 109, 55) -> clip -> (0, 0, 99, 55)
    assert expand_box((-5, 3, 120, 50), 100, 100, 0.1) == (0, 0, 99, 55)


@pytest.mark.parametrize("side, m", [(5, 0), (15, 2), (25, 2), (35, 4)])  # 0.5, 1.5, 2.5, 3.5 -> half to even
def test_expand_box_rounds_half_to_even(side: int, m: int) -> None:
    box = (50, 50, 50 + side - 1, 50 + side - 1)
    assert expand_box(box, 200, 200, 0.1) == (50 - m, 50 - m, 49 + side + m, 49 + side + m)


def test_mask_bbox() -> None:
    lab = np.zeros((5, 6), dtype=np.uint8)
    assert mask_bbox(lab) is None
    lab[1, 2] = 3
    lab[3, 4] = 1
    assert mask_bbox(lab) == (2, 1, 4, 3)


# ---------- resize geometry ----------

@pytest.mark.parametrize("w, h, expected", [
    (100, 50, (224, 112, 0, 56)),
    (50, 100, (112, 224, 56, 0)),
    (3, 2, (224, 149, 0, 37)),     # 2 * 224 / 3 = 149.3 -> 149; (224 - 149) // 2 = 37 (odd pixel at the bottom)
    (30, 30, (224, 224, 0, 0)),
])
def test_fit_geometry(w: int, h: int, expected: tuple) -> None:
    assert fit_geometry(w, h, 224) == expected


def test_crop_resize_pad_keeps_mask_aligned() -> None:
    # 60 x 40 grey image; red square x 20..29, y 10..19 labelled 2; one label-1 pixel at (0, 0) outside the box.
    rgb = np.full((40, 60, 3), 128, dtype=np.uint8)
    rgb[10:20, 20:30] = (255, 0, 0)
    lab = np.zeros((40, 60), dtype=np.uint8)
    lab[10:20, 20:30] = 2
    lab[0, 0] = 1
    # Crop 40 x 20 -> 224 x 112, scale 5.6, pad_top 56. Square in the crop: x 10..19, y 5..14
    # -> output x 56..111, y 56 + 28 = 84 .. 139 (nearest, pixel-centre convention).
    image, out, valid = crop_resize_pad(Image.fromarray(rgb), lab, (10, 5, 49, 24), 224, 255)
    assert image.shape == (3, 224, 224) and image.dtype == torch.float32
    assert out.shape == (224, 224) and out.dtype == torch.int64 and valid.dtype == torch.bool

    ys, xs = torch.nonzero(out == 2, as_tuple=True)
    assert (xs.min().item(), ys.min().item(), xs.max().item(), ys.max().item()) == (56, 84, 111, 139)
    assert not (out == 1).any()                                   # label outside the crop is dropped

    red = image[0] > 1.16                                         # red 2.25, grey 0.07 after Normalize
    iou = (red & (out == 2)).sum() / (red | (out == 2)).sum()
    print(f"red-square vs label-2 IoU = {iou:.3f}")
    assert iou > 0.95

    pad = torch.zeros(224, 224, dtype=torch.bool)
    pad[:56] = pad[168:] = True                                   # 56 + 112 + 56 rows
    assert torch.equal(valid, ~pad)
    assert (image[:, pad] == 0).all()                             # pad exactly 0 after Normalize
    assert (out[pad] == 255).all()
    assert torch.equal(content_mask((10, 5, 49, 24), 224), ~pad)  # no ignore pixels here -> content == valid


# ---------- targets ----------

def test_to_multilabel_hand_example() -> None:
    label = torch.tensor([[0, 1, 3], [255, 2, 0]])
    expected = torch.tensor([
        [[0, 1, 0], [0, 0, 0]],     # channel 0 = id 1
        [[0, 0, 0], [0, 1, 0]],     # channel 1 = id 2
        [[0, 0, 1], [0, 0, 0]],     # channel 2 = id 3
    ], dtype=torch.float32)
    target = to_multilabel(label, 3, 255)
    assert torch.equal(target, expected)
    assert target.sum(0).max() <= 1                               # one-hot: channels are exclusive


def test_to_multilabel_rejects_unknown_ids() -> None:
    with pytest.raises(AssertionError):
        to_multilabel(torch.tensor([[4]]), 3, 255)


# ---------- splits ----------

FRAMES = {"00": 10, "01": 20, "02": 30, "img1": 15, "img2": 25}   # 100 frames


def test_split_lab_sessions_reaches_fraction_and_is_deterministic() -> None:
    val = split_lab_sessions(FRAMES, 0.28, seed=0)
    assert val <= set(FRAMES)
    assert sum(FRAMES[s] for s in val) >= 28
    assert val == split_lab_sessions(dict(reversed(FRAMES.items())), 0.28, seed=0)  # input order irrelevant
    assert len({frozenset(split_lab_sessions(FRAMES, 0.28, s)) for s in range(10)}) > 1


def test_split_lab_sessions_edge_fractions() -> None:
    assert split_lab_sessions(FRAMES, 0.0, seed=0) == set()
    assert split_lab_sessions(FRAMES, 1.0, seed=0) == set(FRAMES)


def test_check_class_coverage() -> None:
    check_class_coverage([0, 1, 2, 2], 3)
    with pytest.raises(ValueError, match=r"\[1\]"):
        check_class_coverage([0, 2], 3)


# ---------- Dataset classes on real samples (skipped without data / cache) ----------

PATHS = load_paths()
needs_iit = pytest.mark.skipif(not (PATHS["cache"] / "iit_aff_masks").exists() or not (PATHS["iit_aff"] / "rgb").exists(),
                               reason="IIT-AFF data or PNG cache missing (scripts/prepare_datasets.py)")
needs_umd = pytest.mark.skipif(not (PATHS["umd_tools"] / "tools").exists(), reason="UMD data missing")

# Normalized range of a [0, 1] image: (0 - mean) / std .. (1 - mean) / std over the 3 channels.
IMAGE_MIN, IMAGE_MAX = (0 - 0.485) / 0.229, (1 - 0.406) / 0.225     # -2.118, 2.640

# (dataset kwargs, sample id): a lab pan, an ImageNet knife, a UMD knife (category split test side)
REAL = [
    pytest.param({"name": "iit_aff", "split": "train"}, "iit/14_00000179/box0", marks=needs_iit),
    pytest.param({"name": "iit_aff", "split": "train"}, "iit/n03624134_8945/box0", marks=needs_iit),
    pytest.param({"name": "umd", "split": "test", "split_kind": "category"}, "umd/knife_01/00000001", marks=needs_umd),
]


@pytest.fixture(scope="module")
def datasets() -> dict:
    """Cache: build each (dataset, split) once (the constructor reads the split file)."""
    return {}


def _get(datasets: dict, kw: dict, sample_id: str):
    key = tuple(sorted(kw.items()))
    if key not in datasets:
        datasets[key] = build_dataset(**kw)
    ds = datasets[key]
    return ds, ds.ids.index(sample_id)


@pytest.mark.parametrize("kw, sample_id", REAL)
def test_real_sample_shapes_and_ranges(datasets: dict, kw: dict, sample_id: str) -> None:
    ds, i = _get(datasets, kw, sample_id)
    s = ds[i]
    k = ds.num_affordances
    assert s["image"].shape == (3, 224, 224) and s["image"].dtype == torch.float32
    assert s["target"].shape == (k, 224, 224) and s["target"].dtype == torch.float32
    assert s["valid"].shape == (224, 224) and s["valid"].dtype == torch.bool
    assert IMAGE_MIN - 1e-4 <= s["image"].min() and s["image"].max() <= IMAGE_MAX + 1e-4
    assert set(s["target"].unique().tolist()) == {0.0, 1.0}
    assert s["target"].sum(0).max() == 1                       # one label per pixel
    assert not s["target"][:, ~s["valid"]].any()               # no target on pad / ignore
    assert (s["image"][:, ~s["valid"]] == 0).all() or kw["name"] == "umd"   # IIT: ignore only on pad
    assert s["id"] == sample_id and 0 <= s["category"] < len(ds.category_names)
    assert s["content"].dtype == torch.bool and torch.equal(s["content"], s["valid"])  # no ignore inside these crops
    print(f"{sample_id}: category {ds.category_names[s['category']]}, valid {s['valid'].float().mean():.2f}, "
          f"affordances {[ds.affordance_names[c] for c in range(k) if s['target'][c].any()]}")


@pytest.mark.parametrize("kw, sample_id", REAL)
def test_real_sample_mask_stays_aligned(datasets: dict, kw: dict, sample_id: str) -> None:
    """Per affordance: raw centroid mapped through crop + scale + pad vs the target centroid, and pixel counts."""
    ds, i = _get(datasets, kw, sample_id)
    img, label, (x0, y0, x1, y1) = ds.load_raw(i)
    target = ds[i]["target"]                                    # (K, 224, 224)
    crop = label[y0:y1 + 1, x0:x1 + 1]                          # (h, w)
    new_w, new_h, left, top = fit_geometry(crop.shape[1], crop.shape[0], 224)
    sx, sy = new_w / crop.shape[1], new_h / crop.shape[0]
    print(f"\n{sample_id}: crop {crop.shape[1]} x {crop.shape[0]} -> {new_w} x {new_h}, scale {sx:.3f} / {sy:.3f}")
    for k in range(1, ds.num_affordances + 1):
        ys, xs = np.nonzero(crop == k)
        if len(xs) == 0:
            assert not target[k - 1].any()
            continue
        # pixel-centre convention: raw pixel x covers [x, x+1) -> output centre left + (x + 0.5) * sx - 0.5
        cx, cy = left + (xs.mean() + 0.5) * sx - 0.5, top + (ys.mean() + 0.5) * sy - 0.5
        oy, ox = torch.nonzero(target[k - 1], as_tuple=True)
        n_exp, n_out = len(xs) * sx * sy, len(ox)
        dist = float(np.hypot(ox.float().mean().item() - cx, oy.float().mean().item() - cy))
        print(f"  {ds.affordance_names[k - 1]:10s} raw {len(xs):7d} px  expected {n_exp:8.1f}  got {n_out:6d} "
              f"({n_out / n_exp - 1:+.1%})  centroid shift {dist:.2f} px")
        assert dist <= 2.0
        if n_exp >= 100:                                        # tiny parts: nearest sampling noise dominates
            assert abs(n_out / n_exp - 1) <= 0.05


@needs_iit
def test_iit_dataset_sizes_match_split_file() -> None:
    counts = json.loads(IIT_SPLIT_PATH.read_text())["counts"]
    for split in ("train", "val", "test"):
        ds = IITAffDataset(split)
        assert len(ds) == counts[split]["crops"] and len(set(ds.ids)) == len(ds)
        assert len({r["uid"] for r in ds.records}) == len(ds)


@needs_umd
def test_umd_dataset_sizes_and_rank() -> None:
    counts = json.loads(UMD_SPLIT_PATH.read_text())["counts"]
    for kind in ("category", "novel"):
        for split in ("train", "val", "test"):
            assert len(UMDDataset(kind, split)) == counts[kind][split]["frames"], (kind, split)
    ds = UMDDataset("category", "test", return_rank=True)
    s = ds[ds.ids.index("umd/knife_01/00000001")]
    rank = s["rank"]                                            # (7, 224, 224) uint8, 0 = not ranked
    assert rank.shape == (7, 224, 224) and rank.dtype == torch.uint8
    labelled = s["target"].any(0)
    assert torch.equal(rank.any(0), labelled)                   # ranks exactly where label.mat is labelled
    best = torch.where(rank == 0, 255, rank.int()).argmin(0)    # rank 1 = most likely
    assert torch.equal(best[labelled], s["target"].argmax(0)[labelled])   # label.mat = top rank (notebook E)
    assert "rank" not in UMDDataset("category", "test")[0]


def test_build_dataset_rejects_unknown_name() -> None:
    with pytest.raises(ValueError):
        build_dataset("coco", "train")
