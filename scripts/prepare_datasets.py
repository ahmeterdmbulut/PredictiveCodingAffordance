"""Build configs/iit_aff_split.json, configs/umd_split.json and the IIT-AFF PNG mask cache.

  python scripts/prepare_datasets.py               # once, on the Mac: write split files + cache
  python scripts/prepare_datasets.py --check       # rebuild from the raw text masks, compare, write nothing
  python scripts/prepare_datasets.py --cache-only  # other machines: build the cache, compare splits from it

Split files are committed and never overwritten without --force. The cache
(cache/iit_aff_masks/<stem>.png, git-ignored) is rebuilt per machine.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_splits import (
    IIT_SPLIT_PATH, UMD_SPLIT_PATH, build_iit_split, build_umd_split, caching_reader, read_iit_list,
    same_split, text_reader, write_split,
)
from src.datasets import iit_group, iit_session, load_data_config, load_paths

# Numbers from notebooks/01_data_inspection.ipynb (sections D, E, F), before our drops and re-split.
NOTEBOOK = {
    "IIT images": 8835, "IIT boxes": 14642, "IIT imagenet images": 6495, "IIT lab images": 2340,
    "IIT lab sessions": 77,
    "official train images / boxes": (4417, 7352), "official val images / boxes": (1767, 2939),
    "official test images / boxes": (2651, 4351),
    "images without labels": 11, "boxes without labels": 196,
    "boxes without labels (train / val / test)": (100, 42, 54), "images > 25 % outside boxes": 32,
    "UMD manual / automatic frames": (9632, 19211),
    "category side 1 tools / frames": (54, 4954), "category side 2 tools / frames": (51, 4678),
    "novel side 1 tools / frames": (76, 6971), "novel side 2 tools / frames": (29, 2661),
}


def ours_before_resplit(iit: dict, umd: dict, root) -> dict:
    """The same quantities as NOTEBOOK, from our split files."""
    recs, drops = iit["records"], iit["dropped"]
    allb = [(r["stem"], "official") for r in recs] + [(d["stem"], d["official_split"]) for d in drops]
    official_val, test = set(read_iit_list(root, "val.txt")), set(read_iit_list(root, "test.txt"))
    off = lambda s: "test" if s in test else "val" if s in official_val else "train"
    stems = {s for s, _ in allb}
    per = {sp: (len({s for s in stems if off(s) == sp}), sum(off(s) == sp for s, _ in allb)) for sp in ("train", "val", "test")}
    d = iit["counts"]["dropped"]
    empty = [x for x in drops if "box_no_labels" in x["reasons"]]
    sides = {}
    for kind, file in (("category", "category_split.txt"), ("novel", "novel_split.txt")):
        c = umd["counts"][kind]
        train = (c["train"]["tools"] + c["val"]["tools"], c["train"]["frames"] + c["val"]["frames"])
        sides[f"{kind} side 1 tools / frames"] = train
        sides[f"{kind} side 2 tools / frames"] = (c["test"]["tools"], c["test"]["frames"])
    return {
        "IIT images": len(stems), "IIT boxes": len(allb),
        "IIT imagenet images": sum(iit_group(s) == "imagenet" for s in stems),
        "IIT lab images": sum(iit_group(s) == "lab" for s in stems),
        "IIT lab sessions": len({iit_session(s) for s in stems if iit_group(s) == "lab"}),
        "official train images / boxes": per["train"], "official val images / boxes": per["val"],
        "official test images / boxes": per["test"],
        "images without labels": d["images_no_labels"], "boxes without labels": d["boxes_no_labels"],
        "boxes without labels (train / val / test)": tuple(sum(x["official_split"] == sp for x in empty)
                                                         for sp in ("train", "val", "test")),
        "images > 25 % outside boxes": d["images_labels_outside_boxes"],
        "UMD manual / automatic frames": (umd["frames_manual"], umd["frames_automatic"]),
        **sides,
    }


def report(iit: dict, umd: dict, root) -> None:
    ours = ours_before_resplit(iit, umd, root)
    print(f"\n{'quantity':45s} {'notebook':>16s} {'ours':>30s}  same")
    for key, nb in NOTEBOOK.items():
        print(f"{key:45s} {str(nb):>16s} {str(ours[key]):>30s}  {'yes' if nb == ours[key] else '--'}")

    c = iit["counts"]
    print(f"\nIIT-AFF after drops and re-split (lab val share {iit['lab_val_frame_share']:.1%}, "
          f"{len(iit['val_sessions'])} val / {len(iit['train_sessions'])} train sessions):")
    for sp in ("train", "val", "test"):
        g = c[sp]["by_group"]
        print(f"  {sp:5s} {c[sp]['images']:5d} images {c[sp]['crops']:6d} crops | imagenet {g['imagenet']['images']:5d} / "
              f"{g['imagenet']['crops']:5d} | lab {g['lab']['images']:5d} / {g['lab']['crops']:5d}")
    print("  val crops per class    :", c["val"]["crops_by_class"])
    print("  lab-val crops per class:", c["lab_val_crops_by_class"])
    print("  dropped:", c["dropped"])
    print("\nUMD tools after val selection:")
    for kind, parts in umd["counts"].items():
        print(f"  {kind:8s}", {sp: f"{v['tools']} tools / {v['frames']} frames / {v['categories']} cat"
                               for sp, v in parts.items()})
        print(f"           val tools: {umd['splits'][kind]['val']}")
        print(f"           categories without val tool: {umd['categories_without_val'][kind]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="rebuild from raw text masks and compare; no writes")
    mode.add_argument("--cache-only", action="store_true", help="build the PNG cache, compare splits; never writes splits")
    parser.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = parser.parse_args()

    cfg, paths = load_data_config(), load_paths()
    compare = args.check or args.cache_only
    existing = [p for p in (IIT_SPLIT_PATH, UMD_SPLIT_PATH) if p.exists()]
    if not compare and existing and not args.force:
        print(f"refusing to overwrite {[p.name for p in existing]}: use --check, --cache-only or --force")
        return 2
    if compare and len(existing) < 2:
        print("split files missing: nothing to compare against")
        return 2

    t0 = time.time()
    reader = text_reader(paths["iit_aff"]) if args.check else caching_reader(paths["iit_aff"], paths["cache"])
    iit = build_iit_split(paths["iit_aff"], cfg, reader)
    umd = build_umd_split(paths["umd_tools"], cfg)
    print(f"built in {time.time() - t0:.0f} s")
    report(iit, umd, paths["iit_aff"])

    if compare:
        ok = True
        for path, built in ((IIT_SPLIT_PATH, iit), (UMD_SPLIT_PATH, umd)):
            same = same_split(json.loads(path.read_text()), built)
            ok &= same
            print(f"{path.name}: {'identical to the committed file' if same else 'DIFFERS from the committed file'}")
        return 0 if ok else 1
    for path, built in ((IIT_SPLIT_PATH, iit), (UMD_SPLIT_PATH, umd)):
        write_split(path, built)
        print(f"wrote {path.relative_to(path.parents[1])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
