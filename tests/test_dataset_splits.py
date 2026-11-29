"""src/dataset_splits.py and the committed split files (configs/iit_aff_split.json, configs/umd_split.json)."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.dataset_splits import (
    IIT_SPLIT_PATH, UMD_SPLIT_PATH, build_iit_split, build_umd_split, dump_split_json, iit_cache_path,
    read_iit_list, read_iit_text_mask, same_split, text_reader, umd_gt_type, umd_val_tools,
)
from src.datasets import IIT_CATEGORIES, load_data_config, load_paths
from src.degrade import SEED_STRIDE

PATHS = load_paths()
needs_iit = pytest.mark.skipif(not (PATHS["iit_aff"] / "rgb").exists(), reason="IIT-AFF data missing")
needs_umd = pytest.mark.skipif(not (PATHS["umd_tools"] / "tools").exists(), reason="UMD data missing")
needs_cache = pytest.mark.skipif(not (PATHS["cache"] / "iit_aff_masks").exists(), reason="no PNG cache (prepare_datasets.py)")


@pytest.fixture(scope="module")
def iit() -> dict:
    return json.loads(IIT_SPLIT_PATH.read_text())


@pytest.fixture(scope="module")
def umd() -> dict:
    return json.loads(UMD_SPLIT_PATH.read_text())


# ---------- helpers (no data) ----------

def test_dump_split_json_roundtrip() -> None:
    data = {"a": 1, "nested": {"x": [1, 2]}, "records": [{"uid": 0, "s": "é"}, {"uid": 1, "s": "b"}], "empty": []}
    text = dump_split_json(data)
    assert json.loads(text) == data
    assert '  {"uid": 0' in text and '  {"uid": 1' in text          # one record per line


def test_same_split_ignores_created_only() -> None:
    assert same_split({"created": "x", "k": 1}, {"created": "y", "k": 1})
    assert not same_split({"created": "x", "k": 1}, {"created": "x", "k": 2})


def test_umd_val_tools_hand_example() -> None:
    category_of = {"a_01": 0, "a_02": 0, "a_03": 0, "b_01": 1, "c_01": 2, "c_02": 2}
    val, without = umd_val_tools(list(category_of), category_of, seed=0)
    assert without == [1]                                          # b has a single train tool
    assert len(val) == 2 and val[0].startswith("a_") and val[1].startswith("c_")
    assert umd_val_tools(list(reversed(category_of)), category_of, seed=0) == (val, without)


# ---------- committed IIT-AFF split ----------

def test_iit_records_consistent(iit: dict) -> None:
    recs = iit["records"]
    assert [r["uid"] for r in recs] == list(range(len(recs))) and len(recs) < SEED_STRIDE
    assert len({(r["stem"], r["box_index"]) for r in recs}) == len(recs)
    assert len(recs) + len(iit["dropped"]) == 14642                # all boxes (notebook D1)
    for split in ("train", "val", "test"):
        assert sum(r["split"] == split for r in recs) == iit["counts"][split]["crops"]


def test_iit_splits_disjoint(iit: dict) -> None:
    stems = {sp: {r["stem"] for r in iit["records"] if r["split"] == sp} for sp in ("train", "val", "test")}
    assert not stems["train"] & stems["val"] and not stems["train"] & stems["test"] and not stems["val"] & stems["test"]
    sessions = {sp: {r["session"] for r in iit["records"] if r["split"] == sp and r["group"] == "lab"}
                for sp in ("train", "val")}
    assert not sessions["train"] & sessions["val"]
    assert sessions["val"] == set(iit["val_sessions"])


def test_iit_whole_val_has_every_class(iit: dict) -> None:
    assert {r["category"] for r in iit["records"] if r["split"] == "val"} == set(range(len(IIT_CATEGORIES)))


@needs_iit
def test_iit_test_is_official_test_minus_drops(iit: dict) -> None:
    root = PATHS["iit_aff"]
    kept = {r["stem"] for r in iit["records"]}
    test_stems = {r["stem"] for r in iit["records"] if r["split"] == "test"}
    assert test_stems == set(read_iit_list(root, "test.txt")) & kept
    trval = {r["stem"] for r in iit["records"] if r["split"] in ("train", "val")}
    assert trval == set(read_iit_list(root, "train_and_val.txt")) & kept
    # ImageNet photos keep the official val.txt assignment
    official_val = set(read_iit_list(root, "val.txt"))
    for r in iit["records"]:
        if r["group"] == "imagenet" and r["split"] != "test":
            assert (r["split"] == "val") == (r["stem"] in official_val), r["stem"]


@needs_iit
@needs_cache
@pytest.mark.parametrize("stem", ["14_00000179", "n03624134_8945", "img5_00000089"])
def test_png_cache_equals_text_mask(stem: str) -> None:
    root = PATHS["iit_aff"]
    with Image.open(root / "rgb" / f"{stem}.jpg") as img:
        w, h = img.size
    png = np.asarray(Image.open(iit_cache_path(PATHS["cache"], stem)))
    assert np.array_equal(png, read_iit_text_mask(root, stem, w, h))


# ---------- committed UMD split ----------

def test_umd_splits_disjoint(umd: dict) -> None:
    all_tools = {r["tool"] for r in umd["records"]}
    names = umd["category_names"]
    category_of = {r["tool"]: r["category"] for r in umd["records"]}
    for kind, parts in umd["splits"].items():
        tr, va, te = (set(parts[s]) for s in ("train", "val", "test"))
        assert not tr & va and not tr & te and not va & te, kind
        assert tr | va | te == all_tools, kind
    novel = umd["splits"]["novel"]
    seen = {category_of[t] for t in novel["train"] + novel["val"]}
    assert not seen & {category_of[t] for t in novel["test"]}      # novel test categories are unseen
    assert umd["categories_without_val"] == {"category": ["pot", "scoop", "shears", "shovel", "tenderizer"],
                                             "novel": []}           # expected by decision, not an error
    assert len(names) == 17


@needs_umd
def test_umd_no_automatic_frames(umd: dict) -> None:
    tools = PATHS["umd_tools"] / "tools"
    frames = {(r["tool"], r["frame"]) for r in umd["records"]}
    assert len(frames) == len(umd["records"]) == 9632
    assert ("knife_01", 2) not in frames and ("knife_01", 1) in frames   # notebook E: frame 2 automatic, 1 manual
    for tool, frame in sorted(frames):
        assert umd_gt_type(tools / tool / f"{tool}_{frame:08d}_label.mat") == "manual", (tool, frame)


# ---------- reproducibility (slow: rebuilds from the raw text masks, ~2 min) ----------

@pytest.mark.slow
@needs_iit
@needs_umd
def test_splits_rebuild_identically(iit: dict, umd: dict) -> None:
    cfg = load_data_config()
    assert same_split(iit, build_iit_split(PATHS["iit_aff"], cfg, text_reader(PATHS["iit_aff"]), progress=False))
    assert same_split(umd, build_umd_split(PATHS["umd_tools"], cfg, progress=False))
