"""Descriptive analysis of the controls vs the main model (CLAUDE.md "Main experiment decisions"), CPU only.

  python scripts/analyze_controls.py

For every test split, from counts.npz (no model), with the SAME bootstrap draws as scripts/analyze_main.py
(same units, strata, n_boot and seed, so the main model's CIs match the main analysis):
  - PC variants (alpha0, lambda0, shuffled, random, target_fb, supervised) on clean + every kind's s2:
    m(0), m(T), gain m(T) - m(0) [CI], and variant - main at t = T [CI]. Every variant's t = 0 equals the
    main model's (asserted), so the last number is also the difference of the two gains.
  - Filter baseline (noise / blur s1..s4, t = 0): each filter on the metric it was chosen for on val
    (filter_miou -> mIoU, filter_top1 -> top-1): filter gain m_filter(0) - m_main(0) [CI], PC gain
    m_main(T) - m_main(0) [CI], and filter - PC = m_filter(0) - m_main(T) [CI]. The other metric of each
    filter run is kept in summary.json.
No outcome labels for controls (descriptive only); no multiple-comparison correction.
Writes results/controls_analysis[_<tag>]_<timestamp>/ (config.json, summary.json, tables.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_main import RUN_PREFIX, Boot, gain_row, load, miou  # noqa: E402
from src.analysis import bootstrap_unit  # noqa: E402

EXPERIMENTS = ROOT / "configs" / "experiments.json"
PC_VARIANTS = ("alpha0", "lambda0", "shuffled", "random", "target_fb", "supervised")
FILTERS = ("filter_miou", "filter_top1")


def latest_run(split: str, condition: str, label: str) -> Path | None:
    """Latest finished test run of (split, condition, variant label); tagged runs (smokes) never match."""
    runs = [p for p in sorted((ROOT / "results").glob(f"{RUN_PREFIX[split]}_test_{condition}_{label}_2*"))
            if (p / "metrics.json").exists()]
    return runs[-1] if runs else None


def metric_at(d: dict, metric: str, t: int) -> np.ndarray:
    """Per-crop input of a metric at timestep t: mIoU -> seed-mean counts [N, K, 3]; top-1 -> correctness [N]."""
    return d["cm"][t] if metric == "miou" else d["corr"][t]


def value(x: np.ndarray, metric: str) -> float:
    return miou(x) if metric == "miou" else float(np.mean(x))


def variant_rows(boot: Boot, main: dict, var: dict, T: int, level: float, metrics: list[str]) -> dict:
    """Per metric: variant m(0), m(T), gain [CI], and variant - main at t = T [CI] (same draws)."""
    out = {}
    for m in metrics:
        v0, vT, mT = metric_at(var, m, 0), metric_at(var, m, T), metric_at(main, m, T)
        out[m] = {"t0": value(v0, m), "tT": value(vT, m), "main_tT": value(mT, m),
                  "gain": gain_row(boot, v0, vT, m, level), "minus_main_tT": gain_row(boot, mT, vT, m, level)}
    return out


def filter_rows(boot: Boot, main: dict, filt: dict, T: int, level: float, metric: str) -> dict:
    """Filter (t = 0 on the filtered image) vs no filter and vs PC, on one metric (same draws)."""
    m0, mT, f0 = metric_at(main, metric, 0), metric_at(main, metric, T), metric_at(filt, metric, 0)
    return {"main_t0": value(m0, metric), "main_tT": value(mT, metric), "filter_t0": value(f0, metric),
            "filter_gain": gain_row(boot, m0, f0, metric, level), "pc_gain": gain_row(boot, m0, mT, metric, level),
            "filter_minus_pc": gain_row(boot, mT, f0, metric, level)}


def check_same_crops_and_t0(main: dict, other: dict, name: str, t0_counts: bool = True) -> None:
    """Same crops in the same order; PC variants must have main's t = 0 counts exactly (t = 0 ignores feedback)."""
    assert np.array_equal(main["ids"], other["ids"]), f"{name}: crops differ from main"
    if t0_counts:
        assert np.array_equal(main["counts"][:, 0], other["counts"][:, 0]), f"{name}: t = 0 counts differ from main"


def analyse_split(split: str, cfg: dict) -> dict:
    T, an = cfg["T"], cfg["analysis"]
    controls = [f"{k}_s{s}" if k != "none" else "clean" for k, s in cfg["conditions"]["controls"]]
    filtered = [f"{k}_s{s}" for k, s in cfg["conditions"]["filter"]]
    mains = {c: latest_run(split, c, "main") for c in dict.fromkeys(controls + filtered)}
    data = {c: load(p) for c, p in mains.items()}
    ids, groups = data["clean"]["ids"], data["clean"]["groups"]
    has_cat = "corr" in data["clean"]
    metrics = ["miou", "top1"] if has_cat else ["miou"]
    units = np.array([bootstrap_unit(i) for i in ids])
    boot = Boot(units, groups.copy(), an["n_boot"], an["boot_seed"])                 # = analyze_main "all" draws
    out = {"n_crops": int(len(ids)), "n_units": boot.n_units, "metrics": metrics,
           "main_runs": {c: p.relative_to(ROOT).as_posix() for c, p in mains.items()},
           "variants": {}, "filters": {}}
    for c in controls:
        main = data[c]
        rows = {"main": variant_rows(boot, main, main, T, an["level"], metrics)}
        runs = {}
        for v in PC_VARIANTS:
            p = latest_run(split, c, v)
            if p is None:
                rows[v] = None                                                       # not run (yet)
                continue
            d = load(p)
            check_same_crops_and_t0(main, d, f"{split} {c} {v}")
            rows[v], runs[v] = variant_rows(boot, main, d, T, an["level"], metrics), p.relative_to(ROOT).as_posix()
        out["variants"][c] = {"runs": runs, "rows": rows}
    for c in filtered:
        main, rows, runs = data[c], {}, {}
        for f in FILTERS:
            p = latest_run(split, c, f)
            if p is None:
                continue
            d = load(p)
            check_same_crops_and_t0(main, d, f"{split} {c} {f}", t0_counts=False)
            runs[f] = p.relative_to(ROOT).as_posix()
            sel = json.loads((p / "config.json").read_text())["filter"]["params"]                # chosen on val
            rows[f] = {"filter": sel, **{m: filter_rows(boot, main, d, T, an["level"], m) for m in metrics}}
        out["filters"][c] = {"runs": runs, "rows": rows}
    return out


def pp(g: dict) -> str:
    return f"{100 * g['gain']:+.2f} [{100 * g['ci'][0]:+.2f}, {100 * g['ci'][1]:+.2f}]"


def tables(summary: dict) -> str:
    T = summary["T"]
    lines = ["# Controls vs main model (test, descriptive, numbers in pp)", "",
             f"Gain = m({T}) - m(0); 'vs main' = variant m({T}) - main m({T}) (equal t = 0, so also the gain "
             "difference). Paired unit bootstrap, same draws as the main analysis. No labels, no "
             "multiple-comparison correction.", ""]
    for split, s in summary["splits"].items():
        lines += [f"## {split} ({s['n_crops']} crops, {s['n_units']} units)", ""]
        for m in s["metrics"]:
            name = "mIoU" if m == "miou" else "top-1"
            lines += [f"### PC variants, {name}", "",
                      f"| condition | variant | t=0 | t={T} | gain [CI] | vs main at t={T} [CI] |", "|---|---|---|---|---|---|"]
            for c, v in s["variants"].items():
                for var, r in v["rows"].items():
                    if r is None:
                        lines.append(f"| {c} | {var} | not run | | | |")
                        continue
                    r = r[m]
                    vs = "-" if var == "main" else pp(r["minus_main_tT"])
                    lines.append(f"| {c} | {var} | {100 * r['t0']:.2f} | {100 * r['tT']:.2f} | {pp(r['gain'])} | {vs} |")
            lines.append("")
        lines += ["### Filter baseline (each filter on the metric it was chosen for on val)", "",
                  f"| condition | metric | filter | no filter t=0 | filter t=0 | main t={T} | filter gain [CI] | "
                  f"PC gain [CI] | filter - PC [CI] |", "|---|---|---|---|---|---|---|---|---|"]
        for c, f in s["filters"].items():
            for run, r in f["rows"].items():
                m = run.split("_")[1]
                if m not in r:
                    continue
                x = r[m]
                lines.append(f"| {c} | {'mIoU' if m == 'miou' else 'top-1'} | {r['filter']} | {100 * x['main_t0']:.2f} | "
                             f"{100 * x['filter_t0']:.2f} | {100 * x['main_tT']:.2f} | {pp(x['filter_gain'])} | "
                             f"{pp(x['pc_gain'])} | {pp(x['filter_minus_pc'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", nargs="+", default=list(RUN_PREFIX))
    p.add_argument("--tag", default="")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    args = p.parse_args()
    cfg = json.loads(EXPERIMENTS.read_text())
    summary = {"T": cfg["T"], "splits": {s: analyse_split(s, cfg) for s in args.splits}}
    out = args.out_root / (f"controls_analysis" + (f"_{args.tag}" if args.tag else "") + f"_{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                 "analysis": cfg["analysis"]}, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "tables.md").write_text(tables(summary))
    print((out / "tables.md").read_text())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
