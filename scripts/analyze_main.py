"""Main-experiment analysis of one split (CLAUDE.md "Main experiment decisions"), CPU only, from counts.npz.

  python scripts/analyze_main.py --split iit_aff
  python scripts/analyze_main.py --split iit_aff --stage val --glob "eval_iit_aff_val_*_main_smoke256_*"   (pipeline check)

Reads the latest main-variant run of every condition (clean + degraded) of the split, checks that all
runs cover the same crops, and computes with ONE set of bootstrap draws per (row, unit set):
  - mIoU (per-crop seed-mean counts) and top-1 (per-crop seed-mean correctness) for t = 0..T;
  - gain t = T - t = 0 with paired unit-bootstrap CI; best t (t >= 1, optimistic) and its gain;
  - recovery ratios R_aff, R_cat (2 pp margin), R_aff - R_cat CI (undefined resamples dropped,
    > 5 % undefined -> no CI), outcome label (whole split, degraded conditions only);
  - descriptive rows: imagenet / lab, lab test crops by session origin, occluded / visible,
    small / large parts (+ FP of absent classes), silhouette-restricted decoder, oracle;
  - clean: decoder - oracle at t = 0 with CI (decides "part-level" vs "affordance-map mIoU" wording).
Writes results/main_analysis_<split>[_<tag>]_<timestamp>/ (config.json, summary.json, tables.md).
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
from src.analysis import (_miou_rows, bootstrap_unit, ci_with_undefined, group_index, group_sums,  # noqa: E402
                          median_part_share, multiplicity_chunks, outcome_label, part_size_split, recovery_ratio)
from src.metrics import iou_f1, nanmean_last  # noqa: E402

EXPERIMENTS = ROOT / "configs" / "experiments.json"
# Val evaluation runs (clean, full val, t = 0..10) that give the part-size thresholds (val medians).
VAL_RUNS = {"iit_aff": "results/eval_iit_aff_val_clean_main_20261129-171033",
            "umd_category": "results/eval_umd_val_clean_main_20261129-224916",
            "umd_novel": "results/eval_umd_val_clean_main_20261129-225707"}
RUN_PREFIX = {"iit_aff": "eval_iit_aff", "umd_category": "eval_umd_category", "umd_novel": "eval_umd_novel"}


def latest_runs(split: str, stage: str, glob: str | None) -> dict[str, Path]:
    """condition -> latest finished run folder (main variant, no tag unless --glob)."""
    pattern = glob or f"{RUN_PREFIX[split]}_{stage}_*_main_2*"
    runs = {}
    for p in sorted((ROOT / "results").glob(pattern)):
        if (p / "metrics.json").exists():
            runs[json.loads((p / "config.json").read_text())["condition"]] = p
    return runs


def load(run: Path) -> dict:
    c = np.load(run / "counts.npz")
    d = {k: c[k] for k in c.files}
    d["cm"] = d["counts"].mean(axis=0)                                   # [T+1, N, K, 3] seed-mean counts
    d["cm_sil"] = d["counts_sil"].mean(axis=0)
    if "cat_logits" in d:
        d["corr"] = (d["cat_logits"].argmax(-1) == d["category"]).mean(axis=0)   # [T+1, N] seed-mean
    for k in ("counts_occluded", "counts_visible"):
        if k in d:
            d[k + "_m"] = d[k].mean(axis=0)
    return d


def miou(counts: np.ndarray) -> float:
    """[N, K, 3] -> mIoU of the summed counts."""
    return float(nanmean_last(iou_f1(np.asarray(counts, np.float64).sum(0))[0]))


class Boot:
    """Paired unit bootstrap over a fixed crop subset; every statistic uses the same draws."""

    def __init__(self, units: np.ndarray, strata: np.ndarray, n_boot: int, seed: int):
        self.index = group_index(units, strata)
        self.n_units = self.index.G
        self.mults = list(multiplicity_chunks(self.index, n_boot, seed))   # drawn once, reused by every statistic

    def miou(self, counts: np.ndarray) -> np.ndarray:
        """[N, K, 3] -> [n_boot] mIoU per resample."""
        s, out = group_sums(counts, self.index), []
        for mult in self.mults:
            out.append(_miou_rows((mult @ s).reshape(len(mult), -1, 3)))
        return np.concatenate(out)

    def top1(self, correct: np.ndarray) -> np.ndarray:
        """[N] -> [n_boot] crop-weighted top-1 per resample."""
        s, out = group_sums(np.stack([correct, np.ones(len(correct))], 1), self.index), []
        for mult in self.mults:
            tot = mult @ s
            out.append(tot[:, 0] / tot[:, 1])
        return np.concatenate(out)


def ci(samples: np.ndarray, level: float) -> list[float]:
    a = (1 - level) / 2
    return [float(v) for v in np.quantile(samples, [a, 1 - a])]


def gain_row(boot: Boot, a, b, kind: str, level: float) -> dict:
    """Gain metric(b) - metric(a) on the full subset with its CI. kind 'miou' ([N,K,3]) or 'top1' ([N])."""
    f = boot.miou if kind == "miou" else boot.top1
    full = (miou(b) - miou(a)) if kind == "miou" else float(np.mean(b) - np.mean(a))
    return {"gain": full, "ci": ci(f(b) - f(a), level), "n_units": boot.n_units}


def curve(d: dict, key: str, sel: np.ndarray) -> list[float]:
    if key == "corr":
        return [float(v) for v in d["corr"][:, sel].mean(1)]
    return [miou(d[key][t][sel]) for t in range(d[key].shape[0])]


def analyse_condition(name: str, d: dict, clean: dict, sel_rows: dict, boots: dict, part, cfg, T: int) -> dict:
    """All numbers of one condition. sel_rows: row name -> boolean crop mask (row 'all' = whole split)."""
    an, level = cfg["analysis"], cfg["analysis"]["level"]
    margin = an["recovery_margin_pp"] / 100
    has_cat = "corr" in d
    out = {"rows": {}}
    for row, sel in sel_rows.items():
        boot = boots[row]
        r = {"n_crops": int(sel.sum()), "n_units": boot.n_units,
             "miou_curve": curve(d, "cm", sel), "miou_sil_curve": curve(d, "cm_sil", sel),
             "oracle_miou": miou(d["object_mask_counts"][sel])}
        r["miou_seed_std_t0_tT"] = [float(np.std([miou(d["counts"][s, t][sel]) for s in range(len(d["counts"]))], ddof=1))
                                    for t in (0, T)]
        r["gain_miou"] = gain_row(boot, d["cm"][0][sel], d["cm"][T][sel], "miou", level)
        r["gain_miou_silhouette"] = gain_row(boot, d["cm_sil"][0][sel], d["cm_sil"][T][sel], "miou", level)
        bt = 1 + int(np.argmax(r["miou_curve"][1:]))
        r["best_t_miou"] = {"t": bt, "optimistic": True, **gain_row(boot, d["cm"][0][sel], d["cm"][bt][sel], "miou", level)}
        if has_cat:
            r["top1_curve"] = curve(d, "corr", sel)
            r["gain_top1"] = gain_row(boot, d["corr"][0][sel], d["corr"][T][sel], "top1", level)
            bt = 1 + int(np.argmax(r["top1_curve"][1:]))
            r["best_t_top1"] = {"t": bt, "optimistic": True, **gain_row(boot, d["corr"][0][sel], d["corr"][bt][sel], "top1", level)}
        if name != "clean":                                               # recovery ratios vs the clean run
            m_c0, m_d0, m_dT = miou(clean["cm"][0][sel]), r["miou_curve"][0], r["miou_curve"][T]
            den_aff = m_c0 - m_d0
            r["recovery"] = {"den_miou": den_aff, "R_miou": float(recovery_ratio(m_d0, m_dT, m_c0)) if den_aff >= margin else None}
            rs_aff = recovery_ratio(boot.miou(d["cm"][0][sel]), boot.miou(d["cm"][T][sel]), boot.miou(clean["cm"][0][sel]))
            if den_aff >= margin:
                r["recovery"]["R_miou_ci"] = ci_with_undefined(rs_aff, level, an["max_undefined_r_share"])
            ok = den_aff >= margin
            if has_cat:
                t_c0, t_d0, t_dT = float(clean["corr"][0][sel].mean()), r["top1_curve"][0], r["top1_curve"][T]
                den_cat = t_c0 - t_d0
                r["recovery"] |= {"den_top1": den_cat,
                                  "R_top1": float(recovery_ratio(t_d0, t_dT, t_c0)) if den_cat >= margin else None}
                rs_cat = recovery_ratio(boot.top1(d["corr"][0][sel]), boot.top1(d["corr"][T][sel]), boot.top1(clean["corr"][0][sel]))
                if den_cat >= margin:
                    r["recovery"]["R_top1_ci"] = ci_with_undefined(rs_cat, level, an["max_undefined_r_share"])
                ok = ok and den_cat >= margin
                r["recovery"]["denominators_ok"] = ok
                if ok:
                    r["recovery"]["R_diff"] = float(r["recovery"]["R_miou"] - r["recovery"]["R_top1"])
                    r["recovery"]["R_diff_ci"] = ci_with_undefined(rs_aff - rs_cat, level, an["max_undefined_r_share"])
            if row == "all":
                rd = r["recovery"].get("R_diff_ci", {})
                r["label"] = outcome_label(*r["gain_miou"]["ci"], has_cat, r["recovery"].get("denominators_ok", False),
                                           rd.get("lo"), rd.get("hi"))
        if "counts_occluded_m" in d and row == "all":                    # occluded / visible pixels
            for k in ("counts_occluded_m", "counts_visible_m"):
                r[k.replace("counts_", "").replace("_m", "")] = {
                    "miou_curve": [miou(d[k][t][sel]) for t in range(T + 1)],
                    "gain": gain_row(boot, d[k][0][sel], d[k][T][sel], "miou", level)}
        if row == "all":                                                 # small / large parts
            small0, large0, absent0 = part_size_split(d["cm"][0], d["gt_pixels"], d["valid_pixels"], part)
            smallT, largeT, absentT = part_size_split(d["cm"][T], d["gt_pixels"], d["valid_pixels"], part)
            r["part_size"] = {"small": {"miou_t0_tT": [miou(small0), miou(smallT)],
                                        "gain": gain_row(boot, small0, smallT, "miou", level)},
                              "large": {"miou_t0_tT": [miou(large0), miou(largeT)],
                                        "gain": gain_row(boot, large0, largeT, "miou", level)},
                              "absent_fp_pixels_t0_tT": [float(absent0.sum()), float(absentT.sum())]}
        out["rows"][row] = r
    return out


def fmt_ci(g: dict, scale: float = 100) -> str:
    return f"{scale * g['gain']:+.2f} [{scale * g['ci'][0]:+.2f}, {scale * g['ci'][1]:+.2f}]"


def tables(summary: dict, T: int) -> str:
    """Markdown tables of the whole-split rows (numbers in pp)."""
    lines = [f"# Main analysis: {summary['split']} ({summary['stage']})", "",
             f"Oracle check (clean, t = 0, decoder - oracle mIoU): {fmt_ci(summary['oracle_check'])} pp, "
             f"{summary['oracle_check']['n_units']} units -> wording: **{summary['oracle_check']['wording']}**", "",
             f"| condition | mIoU t=0 | mIoU t={T} | gain mIoU [CI] | top-1 t=0 | top-1 t={T} | gain top-1 [CI] | "
             f"R_aff | R_cat | R_aff - R_cat [CI] | label |", "|" + "---|" * 11]
    for name, c in summary["conditions"].items():
        r = c["rows"]["all"]
        rec = r.get("recovery", {})
        rd = rec.get("R_diff_ci")
        rdiff = (f"{rec['R_diff']:+.2f} [{rd['lo']:+.2f}, {rd['hi']:+.2f}]" if rd and rd["lo"] is not None
                 else ("no CI (> 5 % undefined)" if rd else "-"))
        top = (f"{100 * r['top1_curve'][0]:.2f} | {100 * r['top1_curve'][T]:.2f} | {fmt_ci(r['gain_top1'])}"
               if "top1_curve" in r else "- | - | -")
        f = lambda v: "-" if v is None else f"{v:.2f}"                     # noqa: E731
        lines.append(f"| {name} | {100 * r['miou_curve'][0]:.2f} | {100 * r['miou_curve'][T]:.2f} | {fmt_ci(r['gain_miou'])} | "
                     f"{top} | {f(rec.get('R_miou'))} | {f(rec.get('R_top1'))} | {rdiff} | {r.get('label', '-')} |")
    lines += ["", "Best t (optimistic, chosen on these crops):", "",
              "| condition | best t mIoU | gain [CI] | best t top-1 | gain [CI] |", "|---|---|---|---|---|"]
    for name, c in summary["conditions"].items():
        r = c["rows"]["all"]
        bt = r.get("best_t_top1")
        lines.append(f"| {name} | {r['best_t_miou']['t']} | {fmt_ci(r['best_t_miou'])} | "
                     f"{bt['t'] if bt else '-'} | {fmt_ci(bt) if bt else '-'} |")
    lines += ["", "Breakdowns, gain mIoU t=0 -> T [CI] (descriptive):", "",
              "| condition | row | crops | units | mIoU t=0 | gain mIoU | gain top-1 | gain silhouette-restricted |",
              "|---|---|---|---|---|---|---|---|"]
    for name, c in summary["conditions"].items():
        for row, r in c["rows"].items():
            lines.append(f"| {name} | {row} | {r['n_crops']} | {r['n_units']} | {100 * r['miou_curve'][0]:.2f} | "
                         f"{fmt_ci(r['gain_miou'])} | {fmt_ci(r['gain_top1']) if 'gain_top1' in r else '-'} | "
                         f"{fmt_ci(r['gain_miou_silhouette'])} |")
    lines += ["", "Part size and occlusion (whole split):", "",
              "| condition | small parts t=0 -> T, gain [CI] | large parts t=0 -> T, gain [CI] | occluded gain [CI] | visible gain [CI] |",
              "|---|---|---|---|---|"]
    for name, c in summary["conditions"].items():
        r = c["rows"]["all"]
        ps = r["part_size"]
        occ = (fmt_ci(r["occluded"]["gain"]), fmt_ci(r["visible"]["gain"])) if "occluded" in r else ("-", "-")
        lines.append(f"| {name} | {100 * ps['small']['miou_t0_tT'][0]:.2f} -> {100 * ps['small']['miou_t0_tT'][1]:.2f}, "
                     f"{fmt_ci(ps['small']['gain'])} | {100 * ps['large']['miou_t0_tT'][0]:.2f} -> "
                     f"{100 * ps['large']['miou_t0_tT'][1]:.2f}, {fmt_ci(ps['large']['gain'])} | {occ[0]} | {occ[1]} |")
    lines += ["", "No multiple-comparison correction (CLAUDE.md). Labels only on whole-split degraded rows."]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=list(VAL_RUNS), required=True)
    p.add_argument("--stage", choices=["test", "val"], default="test")
    p.add_argument("--glob", default=None, help="override the run folder pattern (pipeline checks)")
    p.add_argument("--tag", default="")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    args = p.parse_args()
    cfg = json.loads(EXPERIMENTS.read_text())
    T = cfg["T"]
    runs = latest_runs(args.split, args.stage, args.glob)
    assert "clean" in runs, f"no clean run found: {runs}"
    data = {k: load(v) for k, v in runs.items()}
    clean = data["clean"]
    for k, d in data.items():
        assert np.array_equal(d["ids"], clean["ids"]), f"{k}: crops differ from the clean run"
        assert d["counts"].shape[1] == T + 1, f"{k}: T != {T}"

    ids = clean["ids"]
    units = np.array([bootstrap_unit(i) for i in ids])
    groups = clean["groups"]
    strata = groups.copy()                                               # IIT: imagenet / lab; UMD: one stratum
    sel_rows = {"all": np.ones(len(ids), bool)}
    if args.split == "iit_aff":
        split_cfg = json.loads((ROOT / "configs" / "iit_aff_split.json").read_text())
        val_sessions = set(split_cfg["val_sessions"])
        lab = groups == "lab"
        session = np.array([i.split("/")[1].split("_")[0] for i in ids])
        sel_rows |= {"imagenet": groups == "imagenet", "lab": lab,
                     "lab, train sessions": lab & ~np.isin(session, list(val_sessions)),
                     "lab, val sessions": lab & np.isin(session, list(val_sessions))}
    val = np.load(ROOT / VAL_RUNS[args.split] / "counts.npz")
    part = median_part_share(val["gt_pixels"], val["valid_pixels"])

    an = cfg["analysis"]
    sel_rows = {k: v for k, v in sel_rows.items() if v.any()}
    boots = {k: Boot(units[v], strata[v], an["n_boot"], an["boot_seed"]) for k, v in sel_rows.items()}
    boot = boots["all"]
    lo_hi = ci(boot.miou(clean["cm"][0]) - boot.miou(clean["object_mask_counts"]), an["level"])
    oracle = {"gain": miou(clean["cm"][0]) - miou(clean["object_mask_counts"]), "ci": lo_hi, "n_units": boot.n_units,
              "wording": "part-level" if lo_hi[0] > 0 else "affordance-map mIoU"}
    order = [c for c in ("clean", *[f"{k}_s{s}" for k, s in cfg["conditions"]["all"] if k != "none"]) if c in data]
    summary = {"split": args.split, "stage": args.stage, "T": T, "n_crops": int(len(ids)),
               "runs": {k: runs[k].relative_to(ROOT).as_posix() for k in order},
               "part_size_thresholds": part.tolist(), "oracle_check": oracle,
               "conditions": {k: analyse_condition(k, data[k], clean, sel_rows, boots, part, cfg, T) for k in order}}
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    out = args.out_root / (f"main_analysis_{args.split}_{args.stage}" + (f"_{args.tag}" if args.tag else "") + f"_{stamp}")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "analysis": an, "val_run_for_thresholds": VAL_RUNS[args.split],
                                                 "runs": summary["runs"]}, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "tables.md").write_text(tables(summary, T))
    print((out / "tables.md").read_text())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
