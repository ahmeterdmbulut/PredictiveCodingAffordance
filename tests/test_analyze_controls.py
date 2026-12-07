"""Hand-checkable tests for scripts/analyze_controls.py. Run with: python -m pytest tests/test_analyze_controls.py -v"""
import numpy as np
import pytest

from scripts.analyze_controls import check_same_crops_and_t0, filter_rows, variant_rows
from scripts.analyze_main import Boot


def run(counts_per_t: list[list[list[int]]], corr_per_t: list[list[float]]) -> dict:
    """counts_per_t[t][crop] = [TP, FP, FN] of one class; one seed."""
    c = np.array(counts_per_t, np.float64)[:, :, None, :]                   # [T+1, N, K=1, 3]
    return {"cm": c, "corr": np.array(corr_per_t), "counts": c[None], "ids": np.array(["a/1", "b/1"])}


MAIN = run([[[1, 1, 0], [1, 0, 1]],      # t = 0: TP 2, FP 1, FN 1 -> IoU 2/4
            [[2, 0, 0], [1, 0, 1]]],     # t = 1: TP 3, FP 0, FN 1 -> IoU 3/4
           [[1, 0], [1, 1]])             # top-1 0.5 -> 1.0
BOOT = Boot(np.array(["a", "b"]), np.array(["x", "x"]), n_boot=200, seed=0)


def test_filter_rows_hand_values() -> None:
    filt = run([[[1, 0, 0], [1, 0, 1]]], [[0, 1]])                           # TP 2, FP 0, FN 1 -> 2/3; top-1 0.5
    r = filter_rows(BOOT, MAIN, filt, 1, 0.95, "miou")
    assert r["filter_gain"]["gain"] == pytest.approx(2 / 3 - 1 / 2)
    assert r["pc_gain"]["gain"] == pytest.approx(3 / 4 - 1 / 2)
    assert r["filter_minus_pc"]["gain"] == pytest.approx(2 / 3 - 3 / 4)
    t = filter_rows(BOOT, MAIN, filt, 1, 0.95, "top1")
    assert (t["filter_gain"]["gain"], t["pc_gain"]["gain"], t["filter_minus_pc"]["gain"]) == pytest.approx((0, 0.5, -0.5))


def test_variant_rows_hand_values() -> None:
    var = run([[[1, 1, 0], [1, 0, 1]],    # same t = 0 as main
               [[1, 1, 0], [0, 0, 2]]],   # t = 1: TP 1, FP 1, FN 2 -> 1/4
              [[1, 0], [0, 0]])
    r = variant_rows(BOOT, MAIN, var, 1, 0.95, ["miou", "top1"])
    assert r["miou"]["gain"]["gain"] == pytest.approx(1 / 4 - 1 / 2)
    assert r["miou"]["minus_main_tT"]["gain"] == pytest.approx(1 / 4 - 3 / 4)
    assert r["top1"]["minus_main_tT"]["gain"] == pytest.approx(0 - 1)
    lo, hi = r["miou"]["minus_main_tT"]["ci"]
    assert lo <= hi < 0                                                       # variant worse on both crops


def test_t0_mismatch_is_refused() -> None:
    other = run([[[0, 1, 0], [1, 0, 1]], [[2, 0, 0], [1, 0, 1]]], [[1, 0], [1, 1]])
    with pytest.raises(AssertionError):
        check_same_crops_and_t0(MAIN, other, "x")
    check_same_crops_and_t0(MAIN, other, "x", t0_counts=False)
