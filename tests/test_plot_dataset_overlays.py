"""scripts/plot_dataset_overlays.py: one hand-checked overlay pixel, and a small run into tmp_path."""
import importlib.util
import json

import numpy as np
import pytest
import torch
from PIL import Image

from src.datasets import load_paths
from src.load_predify import ROOT

_spec = importlib.util.spec_from_file_location("plot_dataset_overlays", ROOT / "scripts" / "plot_dataset_overlays.py")
plot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plot)

PATHS = load_paths()
has_data = (PATHS["cache"] / "iit_aff_masks").exists() and (PATHS["umd_tools"] / "tools").exists()


def test_target_panel_hand_example() -> None:
    # 2 x 2 input, all 0 after Normalize -> ImageNet mean (124, 116, 104) after de-normalizing.
    sample = {"image": torch.zeros(3, 2, 2),
              "target": torch.zeros(1, 2, 2), "valid": torch.ones(2, 2, dtype=torch.bool)}
    sample["target"][0, 1, 1] = 1                                  # 'grasp' (230, 25, 75) at (y 1, x 1)
    sample["valid"][0, 0] = False
    rgb = np.asarray(plot.target_panel(sample, ("grasp",)))
    assert tuple(rgb[0, 1]) == (124, 116, 104)                     # plain input
    assert tuple(rgb[0, 0]) == plot.INVALID_RGB                    # not valid -> dark grey
    # 0.45 * 124 + 0.55 * 230 = 182.3; 0.45 * 116 + 0.55 * 25 = 65.95; 0.45 * 104 + 0.55 * 75 = 88.05
    assert tuple(rgb[1, 1]) == (182, 66, 88)


def test_repo_relative_hides_personal_path(tmp_path) -> None:
    assert plot.repo_relative(ROOT / "results") == "results"
    assert plot.repo_relative(ROOT / "results" / "x") == "results/x"     # '/' on Windows too
    assert plot.repo_relative(tmp_path) == str(tmp_path)                 # outside the repo: unchanged


def test_every_affordance_has_a_colour() -> None:
    from src.datasets import IIT_AFFORDANCES, UMD_AFFORDANCES
    for names in (IIT_AFFORDANCES, UMD_AFFORDANCES):
        lut = plot.color_lut(names)
        assert len({tuple(c) for c in lut[1:]}) == len(names)      # distinct, none black


@pytest.mark.skipif(not has_data, reason="IIT-AFF cache or UMD data missing")
def test_main_writes_figures_and_config(tmp_path) -> None:
    out = plot.main(["--figures", "iit_aff", "umd_novel", "--splits", "val", "--n", "2", "--out-root", str(tmp_path)])
    config = json.loads((out / "config.json").read_text())
    assert sorted(config["samples"]) == ["iit_aff_val", "umd_novel_val"]
    for name, ids in config["samples"].items():
        assert len(ids) == 2
        with Image.open(out / f"{name}.png") as fig:
            assert fig.height > 2 * plot.PANEL
    again = plot.main(["--figures", "iit_aff", "--splits", "val", "--n", "2", "--out-root", str(tmp_path / "b")])
    assert json.loads((again / "config.json").read_text())["samples"]["iit_aff_val"] == config["samples"]["iit_aff_val"]
