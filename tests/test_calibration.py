"""Tests for src/calibration.py on hand-written curves. Run with: python -m pytest tests/test_calibration.py -v"""
import numpy as np
import pytest

from src.calibration import first_crossing, grid, monotonicity_violations, severity_for_targets, targets


def test_grids() -> None:
    g = grid("gaussian_noise")
    assert len(g) == 41 and g[0] == 0 and g[-1] == 2.0 and g[6] == 0.3
    assert len(grid("gaussian_blur")) == 33 and grid("gaussian_blur")[-1] == 16.0
    assert len(grid("occlusion")) == 19 and grid("occlusion")[-1] == 0.9


def test_targets_hand_values() -> None:
    assert np.allclose(targets(0.80), [0.72, 0.60, 0.48, 0.32])


def test_linear_curve_gives_exact_params() -> None:
    # acc = 0.8 - 0.4 * param on 0, 0.5, 1, 1.5, 2  -> param = (0.8 - target) / 0.4
    params = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    acc = 0.8 - 0.4 * params
    assert severity_for_targets(params, acc, targets(0.8)) == [0.2, 0.5, 0.8, 1.2]


def test_interpolation_between_grid_points() -> None:
    params = np.array([0.0, 1.0, 2.0])
    acc = np.array([0.9, 0.5, 0.1])
    assert first_crossing(params, acc, 0.7) == pytest.approx(0.5)     # halfway between 0.9 and 0.5
    assert first_crossing(params, acc, 0.5) == pytest.approx(1.0)     # exactly on a grid point
    assert first_crossing(params, acc, 0.9) == 0.0


def test_first_crossing_is_chosen() -> None:
    params = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    acc = np.array([0.8, 0.6, 0.7, 0.4, 0.3])                        # dips below 0.65 at 1, rises, falls again
    assert first_crossing(params, acc, 0.65) == pytest.approx(0.75)


def test_unreachable_target_raises() -> None:
    with pytest.raises(ValueError, match="not reached"):
        first_crossing(np.array([0.0, 1.0]), np.array([0.8, 0.5]), 0.3)


def test_monotonicity_rule() -> None:
    params = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    acc = np.array([0.800, 0.805, 0.700, 0.715, 0.600])               # +0.5 pp (report), +1.5 pp (stop)
    v = monotonicity_violations(params, acc)
    assert [(d["param"], round(d["rise_pp"], 6), d["stop"]) for d in v] == [(1.0, 0.5, False), (3.0, 1.5, True)]
    assert monotonicity_violations(params, np.sort(acc)[::-1]) == []
