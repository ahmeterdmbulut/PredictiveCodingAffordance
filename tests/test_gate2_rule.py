"""Gate 2 rule on synthetic inputs: passes, and fails each deciding sub-rule on its own."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from src.analysis import image_key
from src.gate2 import check_pass_rule, gate2_inputs

BASE = {"T": 10, "miou_t0": [0.55, 0.555, 0.56], "miou_tT": [0.54, 0.545, 0.55],
        "top1_t0": [0.90, 0.905, 0.91], "top1_tT": [0.90, 0.90, 0.91], "oracle_miou": 0.473,
        "bootstrap": {"diff": 0.082, "ci95": [0.07, 0.095]}}


def _with(**kw) -> dict:
    d = copy.deepcopy(BASE)
    for k, v in kw.items():
        if k == "ci_low":
            d["bootstrap"]["ci95"][0] = v
        else:
            d[k] = v
    return d


def test_passes() -> None:
    r = check_pass_rule(BASE)
    assert r["pass"] and all(x["pass"] for x in r["rules"].values())


@pytest.mark.parametrize("inp, rule", [
    (_with(miou_t0=[0.47, 0.47, 0.47]), "a"),               # mean not above the oracle
    (_with(ci_low=-0.001), "a"),                            # CI lower bound not > 0
    (_with(miou_t0=[0.53, 0.55, 0.57]), "b"),               # std 2 pp
    (_with(top1_t0=[0.88, 0.90, 0.92]), "b"),
])
def test_deciding_rules_fail(inp: dict, rule: str) -> None:
    r = check_pass_rule(inp)
    assert not r["rules"][rule]["pass"] and not r["pass"]


@pytest.mark.parametrize("inp", [
    _with(miou_tT=[0.52, 0.525, 0.53]),                     # mean change -3 pp
    _with(miou_tT=[0.51, 0.555, 0.56]),                     # one seed -4 pp (mean -1.33)
    _with(top1_tT=[0.87, 0.88, 0.88]),                      # top-1 -2.8 pp
])
def test_clean_stability_reported_not_deciding(inp: dict) -> None:
    r = check_pass_rule(inp)
    assert not r["rules"]["c"]["pass"] and r["pass"] and r["c_failed_needs_report"]


def test_gate2_inputs_hand_case() -> None:
    """2 seeds, T = 1, 2 crops of one image + 1 of another, K = 1.
    seed 0 t0: TP 3, FP 1 -> 0.75; seed 1 t0: TP 2, FP 2 -> 0.5; oracle: TP 4, FP 4 -> 0.5.
    seed-mean decoder counts: TP 2.5, FP 1.5, FN 1.5 (from FN 1 / 2) -> 2.5 / 5.5.
    """
    counts = np.zeros((2, 2, 3, 1, 3))
    counts[0, 0, 0, 0] = [3, 1, 1]; counts[0, 0, 1:, 0] = 0
    counts[1, 0, 0, 0] = [2, 2, 2]
    counts[:, 1] = counts[:, 0]
    oracle = np.zeros((3, 1, 3)); oracle[0, 0] = [4, 4, 0]
    cat = np.zeros((2, 2, 3, 2)); cat[..., 1] = 1.0                   # always predicts class 1
    inp = gate2_inputs(counts, cat, np.array([1, 1, 0]), oracle,
                       np.array(["iit/a/box0", "iit/a/box1", "iit/b/box0"]), T=1, n_boot=200)
    assert inp["miou_t0"] == pytest.approx([3 / 5, 2 / 6])
    assert inp["oracle_miou"] == pytest.approx(0.5)
    assert inp["top1_t0"] == pytest.approx([2 / 3, 2 / 3])
    assert inp["bootstrap"]["diff"] == pytest.approx(2.5 / 5.5 - 0.5)
    assert inp["bootstrap"]["n_groups"] == 2


def test_image_key() -> None:
    assert image_key("iit/14_00000179/box2") == "iit/14_00000179"
    assert image_key("umd/knife_01/00000003") == "umd/knife_01/00000003"


def test_without_category_readout() -> None:
    """UMD novel: no top-1. (b) and (c) use mIoU only; top-1 details are 'n/a'."""
    r = check_pass_rule(_with(top1_t0=None, top1_tT=None))
    assert r["pass"] and r["rules"]["b"]["detail"]["std_top1_t0"] == "n/a"
    assert r["rules"]["c"]["detail"]["top1_mean_change"] == "n/a"
    assert not check_pass_rule(_with(top1_t0=None, top1_tT=None, miou_t0=[0.53, 0.55, 0.57]))["rules"]["b"]["pass"]


def test_gate2_inputs_without_category() -> None:
    counts = np.zeros((2, 2, 2, 1, 3)); counts[:, :, 0, 0] = [3, 1, 0]
    oracle = np.zeros((2, 1, 3)); oracle[0, 0] = [3, 3, 0]
    inp = gate2_inputs(counts, None, np.array([0, 0]), oracle, np.array(["umd/a/1", "umd/a/2"]), T=1, n_boot=50)
    assert inp["top1_t0"] is None and inp["miou_t0"] == pytest.approx([0.75, 0.75])
