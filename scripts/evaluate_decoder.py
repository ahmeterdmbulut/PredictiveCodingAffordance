"""Evaluate a trained decoder run with PVGG16 (fixed + PCoderN) at t = 0..T on clean or degraded crops.

Usage (repo root):
  python scripts/evaluate_decoder.py --train-run results/train_decoder_iit_aff_<stamp> --split val --device cuda
  python scripts/evaluate_decoder.py --train-run <run> --split val --n-crops 64 --tag smoke
  python scripts/evaluate_decoder.py --train-run <run> --split val --degradation occlusion --severity 4       --degradation-config results/degrade_calibration_<...>/proposed.json --n-crops 128 --tag provisional
  python scripts/evaluate_decoder.py --train-run <run> --split val --degradation gaussian_noise --severity 2 --variant alpha0 --no-fbw
  python scripts/evaluate_decoder.py --train-run <run> --split val --degradation gaussian_blur --severity 2 --filter-metric miou --T 0 --filters-file <val selection>
Writes results/eval_<dataset>[_<split kind>]_<split>_<condition>_<variant>[_<tag>]_<timestamp>/ (condition =
clean or <degradation>_s<severity>; variant = main, a control of src/variants.py, target_fb (feedback
weights and sqrt(C) from scripts/train_feedback.py via --weights-dir / --c-sqrt-file), supervised (feedback
weights from scripts/train_supervised.py via --weights-dir, official sqrt(C)) or filter_<metric>
(filter baseline: the degraded image is filtered with the point chosen on val for that metric,
configs/filters.json, then read out; use --T 0)) with config.json, counts.npz, metrics.json, timing.json and, clean
only, drift.npz, drift_summary.json. Severity values come from configs/degradations.json (frozen,
user-approved); any other --degradation-config (e.g. a calibration's proposed.json) marks the run
provisional and is refused on the test split. The test split needs --allow-test
(only after Gate 2, with the user's go-ahead). On the full val split, t = 0 counts are compared
with the plain-VGG16 val counts saved by training (t = 0 consistency check).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import warnings
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import build_dataset  # noqa: E402
from src.degrade import KINDS, degrade  # noqa: E402
from src.evaluate import load_heads, run_condition  # noqa: E402
from src.gate1 import drift_summary  # noqa: E402
from src.filters import FILTERED_KINDS, apply_filter  # noqa: E402
from src.load_predify import DEFAULT_C_SQRT_PATH, HP_SETS, build_pvgg16, c_sqrt_values, get_device  # noqa: E402
from src.metrics import iou_f1, nanmean_last, segmentation_scores, top1_correct  # noqa: E402
from src.train_decoder import make_loader  # noqa: E402
from src.variants import VARIANTS, apply_variant  # noqa: E402


FROZEN_DEGRADATIONS = ROOT / "configs" / "degradations.json"
APPROVED_FILTERS = ROOT / "configs" / "filters.json"        # user-approved val selection (CLAUDE.md control 5)
DEFAULT_WEIGHTS = ROOT / "weights/predify/weights_pvgg16_imagenet"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-run", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--T", type=int, default=None, help="default: configs/decoder.json eval.T")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-crops", type=int, default=None, help="first N crops (smoke runs only)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-fbw", action="store_true", help="skip weighted F-beta (CPU-heavy; speed tests)")
    p.add_argument("--log-every", type=int, default=10, help="progress line every N batches (0 = off)")
    p.add_argument("--degradation", choices=["none", *KINDS], default="none")
    p.add_argument("--severity", type=int, choices=[1, 2, 3, 4], default=None)
    p.add_argument("--degradation-config", type=Path, default=FROZEN_DEGRADATIONS)
    p.add_argument("--tag", default="")
    p.add_argument("--variant", choices=[*VARIANTS, "target_fb", "supervised"], default="main")
    p.add_argument("--filter-metric", choices=["miou", "top1"], default=None,
                   help="filter baseline: apply the filter selected on val for this metric (variant main, --T 0)")
    p.add_argument("--filters-file", type=Path, default=APPROVED_FILTERS)
    p.add_argument("--c-sqrt-file", type=Path, default=DEFAULT_C_SQRT_PATH)
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--external-dir", type=Path, default=ROOT / "external")
    p.add_argument("--out-root", type=Path, default=ROOT / "results")
    return p.parse_args()


def severity_value(path: Path, dataset: str, kind: str, severity: int) -> float:
    """Parameter of one severity: a calibration proposed.json ({"dataset", "severities"}) or the frozen
    configs/degradations.json ({dataset: {"severities": {kind: [s1..s4]}}}; UMD novel uses "umd")."""
    data = json.loads(path.read_text())
    if "severities" in data:
        assert data["dataset"] == dataset, (path, data["dataset"], dataset)
        values = data["severities"][kind]
    else:
        values = data[dataset]["severities"][kind]
    assert len(values) == 4, values
    return float(values[severity - 1])


def _rel(path: Path) -> str:
    """Repo-relative path for printing (absolute if outside the repo)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def selected_filter(path: Path, split_key: str, condition: str, metric: str) -> dict:
    """Filter point chosen on val: configs/filters.json {split_key: {condition: {metric: {"filter": ...}}}}
    (or one scripts/select_filters.py selected.json, {"selected": {condition: ...}}, for val smokes)."""
    data = json.loads(path.read_text())
    table = data["selected"] if "selected" in data else data[split_key]
    return dict(table[condition][metric]["filter"])


def check_variant_args(args: argparse.Namespace) -> None:
    """Refuse inconsistent variant / filter / weights combinations."""
    own_weights = args.weights_dir.resolve() != DEFAULT_WEIGHTS.resolve()
    own_c_sqrt = args.c_sqrt_file.resolve() != DEFAULT_C_SQRT_PATH.resolve()
    if args.variant == "target_fb" and not (own_weights and own_c_sqrt):
        sys.exit("target_fb needs --weights-dir and --c-sqrt-file from scripts/train_feedback.py")
    if args.variant == "supervised" and (not own_weights or own_c_sqrt):
        sys.exit("supervised needs --weights-dir from scripts/train_supervised.py and the official sqrt(C)")
    if args.variant not in ("target_fb", "supervised") and (own_weights or own_c_sqrt):
        sys.exit("--weights-dir / --c-sqrt-file only with --variant target_fb or supervised")
    if args.filter_metric is not None:
        if args.variant != "main" or args.degradation not in FILTERED_KINDS:
            sys.exit(f"--filter-metric needs --variant main and --degradation in {FILTERED_KINDS}")
        if args.split == "test" and args.filters_file.resolve() != APPROVED_FILTERS.resolve():
            sys.exit("On the test split the filter comes only from the user-approved configs/filters.json.")
        if not args.filters_file.exists():
            sys.exit(f"{args.filters_file} is missing (filter selection must be approved by the user first)")


def miou_curve(counts: np.ndarray) -> np.ndarray:
    """counts [..., N, K, 3] -> mIoU [...] (sum over crops first)."""
    iou, _ = iou_f1(counts.sum(axis=-3))
    return nanmean_last(iou)


def t0_consistency(train_dir: Path, counts: np.ndarray, cat_logits: np.ndarray | None, seeds: list[int]) -> dict:
    """PVGG16 t = 0 val counts vs the plain-VGG16 val counts of the selected checkpoint (saved in training)."""
    out = {}
    for s, seed in enumerate(seeds):
        ref = np.load(train_dir / f"seed{seed}" / "val_t0.npz")
        d = np.abs(counts[s, 0].astype(np.int64) - ref["counts"].astype(np.int64))
        rec = {"counts_equal": bool(d.max() == 0), "max_abs_count_diff": int(d.max()),
               "total_abs_count_diff": int(d.sum()), "total_count": int(ref["counts"].sum()),
               "rel_diff": float(d.sum() / max(ref["counts"].sum(), 1)),
               "miou_abs_diff": float(abs(miou_curve(counts[s, 0]) - miou_curve(ref["counts"])))}
        if cat_logits is not None and ref["cat_logits"].size:
            rec["cat_logits_max_abs_diff"] = float(np.abs(cat_logits[s, 0] - ref["cat_logits"]).max())
            rec["cat_argmax_equal"] = bool((cat_logits[s, 0].argmax(1) == ref["cat_logits"].argmax(1)).all())
        out[str(seed)] = rec
    out["pass"] = all(r["rel_diff"] <= 1e-6 and r.get("cat_argmax_equal", True) for r in out.values() if isinstance(r, dict))
    return out


def summarize(rec, names: tuple[str, ...], seeds: list[int]) -> dict:
    """Per seed and t: mIoU, mean F1, top-1; seed means; silhouette-restricted mIoU; oracle; groups."""
    m = {"n_crops": int(len(rec.ids)), "seeds": seeds,
         "miou": miou_curve(rec.counts).tolist(),                       # [S][T+1]
         "miou_silhouette": miou_curve(rec.counts_sil).tolist(),
         "miou_seed_mean_counts": miou_curve(rec.counts.mean(axis=0)).tolist(),
         "oracle": segmentation_scores(rec.object_mask_counts, names)}
    _, f1 = iou_f1(rec.counts.sum(axis=2))
    m["mean_f1"] = nanmean_last(f1).tolist()
    m["per_class_t0"] = {str(seed): segmentation_scores(rec.counts[s, 0], names) for s, seed in enumerate(seeds)}
    T = rec.counts.shape[1] - 1
    m[f"per_class_t{T}"] = {str(seed): segmentation_scores(rec.counts[s, T], names) for s, seed in enumerate(seeds)}
    if rec.counts_occluded is not None:                                 # occlusion: occluded vs visible pixels
        m["miou_occluded"] = miou_curve(rec.counts_occluded).tolist()
        m["miou_visible"] = miou_curve(rec.counts_visible).tolist()
        m["occluded_share"] = {"mean": float(rec.occluded_share.mean()), "min": float(rec.occluded_share.min()),
                               "max": float(rec.occluded_share.max())}
    if rec.cat_logits is not None:
        m["top1"] = top1_correct(rec.cat_logits, rec.category).mean(axis=-1).tolist()   # [S][T+1]
    if rec.fbw is not None:                                           # [S, n_ts, N, K]
        with warnings.catch_warnings():                               # classes absent from every crop -> NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            per_class = np.nanmean(rec.fbw, axis=2)                    # [S, n_ts, K]: mean over crops with the class
        m["fbw"] = {"protocol": "per crop and affordance present, mean over crops, then over affordances",
                    "t": rec.fbw_ts.tolist(), "mean": nanmean_last(per_class).tolist(),
                    "per_class_seed_mean": {str(t): dict(zip(names, per_class[:, i].mean(0).tolist()))
                                            for i, t in enumerate(rec.fbw_ts.tolist())}}
    m["groups"] = {}
    for g in sorted(set(rec.groups.tolist())):
        sel = rec.groups == g
        m["groups"][g] = {"n_crops": int(sel.sum()), "miou": miou_curve(rec.counts[:, :, sel]).tolist(),
                          "oracle_miou": float(miou_curve(rec.object_mask_counts[sel]))}
        if rec.cat_logits is not None:
            m["groups"][g]["top1"] = top1_correct(rec.cat_logits[:, :, sel], rec.category[sel]).mean(-1).tolist()
    return m


def main() -> None:
    args = parse_args()
    if args.split == "test" and not args.allow_test:
        sys.exit("The test split needs --allow-test (only after Gate 2, with the user's go-ahead).")
    degraded = args.degradation != "none"
    if degraded and args.severity is None:
        sys.exit("--degradation needs --severity 1..4")
    check_variant_args(args)
    cfg_path = args.degradation_config if args.degradation_config.is_absolute() else ROOT / args.degradation_config
    provisional = degraded and cfg_path.resolve() != FROZEN_DEGRADATIONS.resolve()
    if args.split == "test" and provisional:
        sys.exit("The test split only runs with the frozen configs/degradations.json.")
    train_dir = args.train_run if args.train_run.is_absolute() else ROOT / args.train_run
    tcfg = json.loads((train_dir / "config.json").read_text())
    dcfg = tcfg["decoder_config"]
    T = args.T if args.T is not None else dcfg["eval"]["T"]
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)

    targs = tcfg["args"]
    kw = {"split_kind": targs["split_kind"]} if targs["dataset"] == "umd" else {}
    ds = build_dataset(targs["dataset"], args.split, **kw)
    sub = ds if args.n_crops is None else Subset(ds, list(range(min(args.n_crops, len(ds)))))
    loader = make_loader(sub, args.batch_size, args.num_workers)
    net = build_pvgg16(weights_dir=args.weights_dir, external_dir=args.external_dir,
                       pcoder_type="PCoderN", hp_set="fixed", device=device, c_sqrt_path=args.c_sqrt_file)
    variant_record = apply_variant(net, args.variant) if args.variant in VARIANTS else \
        {"variant": args.variant, "seed": None, "weights_dir": str(args.weights_dir)}
    heads = load_heads(train_dir, tcfg, device)
    param = severity_value(cfg_path, targs["dataset"], args.degradation, args.severity) if degraded else None
    kind = f"_{targs['split_kind']}" if targs["dataset"] == "umd" else ""      # UMD category / novel
    condition = f"{args.degradation}_s{args.severity}" if degraded else "clean"
    split_key = f"{targs['dataset']}{kind}"                                    # iit_aff, umd_category, umd_novel
    filt = selected_filter(args.filters_file, split_key, condition, args.filter_metric) if args.filter_metric else None

    def degrade_fn(x: torch.Tensor, batch: dict) -> tuple[torch.Tensor, torch.Tensor | None]:
        content = batch["content"].to(device)
        xd, occ = degrade(x, content, batch["uid"].tolist(), args.degradation, param)
        return (xd if filt is None else apply_filter(xd, content, args.degradation, filt)), occ

    fbw_ts = () if args.no_fbw else tuple(sorted({0, T}))
    label = f"filter_{args.filter_metric}" if args.filter_metric else args.variant
    name = f"eval_{targs['dataset']}{kind}_{args.split}_{condition}_{label}" + (f"_{args.tag}" if args.tag else "")
    out = args.out_root / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
              | {"out_root": "results", "train_run": train_dir.relative_to(ROOT).as_posix()},
              "T": T, "n_crops": len(sub), "condition": condition, "pc_variant": label, "variant": variant_record,
              "filter": ({"metric": args.filter_metric, "params": filt, "file": str(args.filters_file)} if filt else None),
              "degradation": {"kind": args.degradation, "severity": args.severity, "param": param,
                              "config": cfg_path.relative_to(ROOT).as_posix() if degraded else None,
                              "provisional": provisional},
              "hp_values": HP_SETS["fixed"], "hp_values_used": variant_record.get("hp_values"),
              "c_sqrt": c_sqrt_values(net), "c_sqrt_file": str(args.c_sqrt_file),
              "threshold_logit": dcfg["threshold_logit"], "fbw_ts": list(fbw_ts), "pid": os.getpid(), "readout_chunk": dcfg["eval"]["readout_chunk"],
              "drift": (f"||rep(t) - rep(0)|| / ||rep(0)|| (full map) on every {dcfg['eval']['drift_stride']}-th crop"
                        if not degraded else None),
              "torch": torch.__version__, "platform": platform.platform(),
              "cuda_device": torch.cuda.get_device_name() if device.type == "cuda" else None}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Writing to {_rel(out)} ({len(sub)} crops, T = {T}, batch {args.batch_size}, "
          f"pid {os.getpid()})", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    rec = run_condition(net, heads, loader, T, device, dcfg["threshold_logit"],
                        dcfg["eval"]["readout_chunk"], None if degraded else dcfg["eval"]["drift_stride"],
                        fbw_ts=fbw_ts, log_every=args.log_every, degrade_fn=degrade_fn if degraded else None)
    arrays = {k: v for k, v in asdict(rec).items() if isinstance(v, np.ndarray)}
    np.savez_compressed(out / "counts.npz", **{k: v for k, v in arrays.items() if not k.startswith("drift")})
    metrics = summarize(rec, ds.affordance_names, heads.seeds)
    if provisional:
        metrics["provisional"] = "severity from an unapproved calibration proposal"
    if args.split == "val" and len(sub) == tcfg["n_val"] and not degraded:      # same crops as the training-time val pass
        metrics["t0_consistency"] = t0_consistency(train_dir, rec.counts, rec.cat_logits, heads.seeds)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if rec.drift is not None:
        np.savez_compressed(out / "drift.npz", drift=rec.drift, rows=rec.drift_rows)
        (out / "drift_summary.json").write_text(json.dumps(
            {"n_crops": int(rec.drift.shape[1]), "definition": config["drift"], **drift_summary(rec.drift)},
            indent=2) + "\n")
    timing = {"seconds": rec.seconds, "s_per_image": rec.seconds / len(sub)}
    if device.type == "cuda":
        timing["gpu_memory"] = {"max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                                "max_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    for s, seed in enumerate(heads.seeds):
        line = f"seed {seed}: mIoU t=0 {metrics['miou'][s][0]:.4f} -> t={T} {metrics['miou'][s][T]:.4f}"
        if "top1" in metrics:
            line += f" | top-1 {metrics['top1'][s][0]:.4f} -> {metrics['top1'][s][T]:.4f}"
        print(line)
    print(f"oracle mIoU {metrics['oracle']['miou']:.4f}; {timing['s_per_image']:.3f} s/image; "
          f"{json.dumps(timing.get('gpu_memory', {}))}")
    if "t0_consistency" in metrics:
        print(f"t = 0 consistency: {'PASS' if metrics['t0_consistency']['pass'] else 'FAIL'}")
    print(f"Saved to {_rel(out)}")


if __name__ == "__main__":
    main()
