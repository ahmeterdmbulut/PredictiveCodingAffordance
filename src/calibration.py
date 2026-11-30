"""Severity calibration on validation (CLAUDE.md "Degradation decisions"), pure numpy.

Given a measured curve top-1(param) on a parameter grid, each severity is the parameter at which
top-1 first falls to clean * (1 - d), d in DROPS, by linear interpolation between neighbouring
grid points. A target that is never reached raises (no silent boundary value).
"""
from __future__ import annotations

import numpy as np

DROPS = (0.10, 0.25, 0.40, 0.60)   # relative drop of clean top-1 per severity 1..4
RISE_TOL_PP = 1.0                  # a rise of more than this (percentage points) is a hard stop
GRIDS = {                          # inclusive grids, param 0 = clean
    "gaussian_noise": (0.0, 2.0, 0.05),    # sigma, normalized-image units
    "gaussian_blur": (0.0, 16.0, 0.5),     # sigma, px at 224
    "occlusion": (0.0, 0.9, 0.05),         # covered share of content
}


def grid(kind: str) -> np.ndarray:
    """Grid of one degradation kind, rounded to avoid float steps (e.g. 0.30000000000000004)."""
    lo, hi, step = GRIDS[kind]
    return np.round(np.arange(round((hi - lo) / step) + 1) * step + lo, 6)


def targets(clean: float, drops: tuple[float, ...] = DROPS) -> np.ndarray:
    """Target accuracies clean * (1 - d)."""
    return np.array([clean * (1 - d) for d in drops])


def first_crossing(params: np.ndarray, acc: np.ndarray, target: float) -> float:
    """Smallest param where the piecewise-linear curve acc(param) reaches <= target.

    params strictly increasing, acc[0] = clean. Raises ValueError if the target is never reached."""
    params, acc = np.asarray(params, float), np.asarray(acc, float)
    assert params.ndim == 1 and params.shape == acc.shape and np.all(np.diff(params) > 0)
    hit = np.nonzero(acc <= target)[0]
    if len(hit) == 0:
        raise ValueError(f"target {target:.4f} not reached (min acc {acc.min():.4f} at param {params[acc.argmin()]})")
    i = int(hit[0])
    if i == 0:
        return float(params[0])
    a0, a1 = acc[i - 1], acc[i]                                         # a0 > target >= a1
    return float(params[i - 1] + (a0 - target) / (a0 - a1) * (params[i] - params[i - 1]))


def severity_for_targets(params: np.ndarray, acc: np.ndarray, target_acc: np.ndarray,
                         decimals: int = 2) -> list[float]:
    """Severity parameters for every target, rounded; raises if one is not reached."""
    return [round(first_crossing(params, acc, t), decimals) for t in target_acc]


def monotonicity_violations(params: np.ndarray, acc: np.ndarray, tol_pp: float = RISE_TOL_PP) -> list[dict]:
    """Every grid point where acc rises above the running minimum of earlier points.

    acc as a fraction. Returns dicts {param, acc, prev_min, rise_pp, stop}; stop = rise > tol_pp."""
    out, run_min = [], float(acc[0])
    for p, a in zip(params[1:], acc[1:]):
        if a > run_min:
            rise = 100 * (a - run_min)
            out.append({"param": float(p), "acc": float(a), "prev_min": run_min, "rise_pp": rise,
                        "stop": bool(rise > tol_pp)})
        run_min = min(run_min, float(a))
    return out
