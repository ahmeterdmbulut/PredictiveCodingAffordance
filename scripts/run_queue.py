"""Run the main-experiment evaluations of one (variant, split) one after another, with hard-stop checks.

Usage (repo root):
  python scripts/run_queue.py --variant main --split iit_aff --allow-test --dry-run
  python scripts/run_queue.py --variant main --split iit_aff --allow-test
  python scripts/run_queue.py --variant alpha0 --split umd_novel --allow-test
  python scripts/run_queue.py --variant filter --split iit_aff --allow-test   (needs configs/filters.json)

Jobs come from configs/experiments.json (CLAUDE.md "Main experiment decisions"): one call of
scripts/evaluate_decoder.py per condition, in config order, one GPU job at a time. A condition whose
result folder already has a metrics.json is skipped, so a stopped queue can be restarted.
Before each job its duration is estimated; a job that would end after the deadline is not started.
Hard stops (the queue stops, nothing later runs): non-zero exit, missing outputs, non-finite counts or
metrics, occluded + visible != all counts, a job that took more than 2x its estimate, or (control
variants) t = 0 counts / category argmax not identical to the main run of the same condition.
Writes results/queue_<variant>_<split>_<stamp>/ (config.json, queue.log, status.json).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_eval_counts import compare  # noqa: E402

EXPERIMENTS = ROOT / "configs" / "experiments.json"
S_PER_IMAGE = {True: 0.40, False: 0.338}     # measured (REPORT_decoder.md step 7): F-beta at 2 t on / off
START_UP_S = 60.0


def result_prefix(split: str, condition: str, variant: str) -> str:
    """Folder name prefix written by evaluate_decoder.py for a test run without tag."""
    dataset = {"iit_aff": "iit_aff", "umd_category": "umd_category", "umd_novel": "umd_novel"}[split]
    return f"eval_{dataset}_test_{condition}_{variant}_2"   # '_2' = start of the timestamp (no tag)


def done_folder(split: str, condition: str, variant: str) -> Path | None:
    """Latest finished result folder of this job, or None."""
    hits = sorted(p for p in (ROOT / "results").glob(result_prefix(split, condition, variant) + "*") if (p / "metrics.json").exists())
    return hits[-1] if hits else None


def check_run(folder: Path) -> list[str]:
    """Hard-stop checks on one finished run -> list of problems (empty = ok)."""
    problems = []
    for f in ("config.json", "counts.npz", "metrics.json", "timing.json"):
        if not (folder / f).exists():
            problems.append(f"missing {f}")
    if problems:
        return problems
    c = np.load(folder / "counts.npz")
    for k in ("counts", "counts_sil"):
        if c[k].min() < 0:
            problems.append(f"{k} has negative entries")
    if "cat_logits" in c and not np.isfinite(c["cat_logits"]).all():
        problems.append("cat_logits not finite")
    if "counts_occluded" in c and not np.array_equal(c["counts_occluded"] + c["counts_visible"], c["counts"]):
        problems.append("counts_occluded + counts_visible != counts")
    m = json.loads((folder / "metrics.json").read_text())
    for k in ("miou", "miou_seed_mean_counts", "top1"):
        if k in m and not np.isfinite(np.asarray(m[k], dtype=float)).all():
            problems.append(f"metrics {k} not finite")
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default="main")
    p.add_argument("--split", choices=["iit_aff", "umd_category", "umd_novel"], required=True)
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.allow_test:
        sys.exit("The queue runs on the test split and needs --allow-test.")
    if args.variant not in ("main", "alpha0", "lambda0", "shuffled", "random", "filter"):
        sys.exit(f"variant {args.variant} is not implemented in evaluate_decoder.py")
    if args.variant == "filter" and not (ROOT / "configs" / "filters.json").exists():
        sys.exit("configs/filters.json (user-approved filter selection) is missing.")
    cfg = json.loads(EXPERIMENTS.read_text())
    var = cfg["variants"][args.variant]
    split = cfg["splits"][args.split]
    fbw = bool(var["fbw_ts"])
    deadline = datetime.fromisoformat(cfg["deadline"])
    T = var.get("T", cfg["T"])
    est = split["n_test_crops"] * S_PER_IMAGE[fbw] * (T + 1) / (cfg["T"] + 1) + START_UP_S
    run_variants = [f"filter_{m}" for m in var["select_for"]] if args.variant == "filter" else [args.variant]
    if args.split == "umd_novel":                         # no category read-out: no top-1 filter
        run_variants = [v for v in run_variants if v != "filter_top1"]
    jobs = [(k, s, v) for k, s in cfg["conditions"][var["conditions"]] for v in run_variants]

    out = ROOT / "results" / f"queue_{args.variant}_{args.split}_{datetime.now():%Y%m%d-%H%M%S}"
    if not args.dry_run:
        out.mkdir(parents=True)
        (out / "config.json").write_text(json.dumps({"args": vars(args), "jobs": jobs, "estimate_s_per_job": est,
                                                      "deadline": cfg["deadline"]}, indent=2) + "\n")
    log = (out / "queue.log").open("a", encoding="utf-8") if not args.dry_run else None

    def say(msg: str) -> None:
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        if log:
            log.write(line + "\n")
            log.flush()

    status = []
    say(f"{len(jobs)} jobs, estimate {est / 60:.1f} min each, deadline {deadline}")
    for kind, sev, run_var in jobs:
        condition = "clean" if kind == "none" else f"{kind}_s{sev}"
        prev = done_folder(args.split, condition, run_var)
        if prev is not None:
            say(f"skip {condition} {run_var}: done in {prev.name}")
            status.append({"condition": condition, "variant": run_var, "state": "skipped", "folder": prev.name})
            continue
        if datetime.now().timestamp() + est > deadline.timestamp():
            say(f"STOP before {condition}: would end after the deadline")
            break
        cmd = [sys.executable, "scripts/evaluate_decoder.py", "--train-run", split["train_run"], "--split", "test",
               "--allow-test", "--device", args.device, "--log-every", "50"]
        if kind != "none":
            cmd += ["--degradation", kind, "--severity", str(sev)]
        if run_var.startswith("filter_"):
            cmd += ["--filter-metric", run_var.removeprefix("filter_"), "--T", str(T)]
        elif run_var != "main":
            cmd += ["--variant", run_var]
        if not fbw:
            cmd += ["--no-fbw"]
        say(f"start {condition}: {' '.join(cmd[1:])}")
        if args.dry_run:
            continue
        t0 = time.perf_counter()
        with (out / f"{condition}.log").open("w", encoding="utf-8") as f:
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        secs = time.perf_counter() - t0
        folder = done_folder(args.split, condition, run_var)
        problems = [f"exit code {code}"] if code else []
        problems += ["no result folder with metrics.json"] if folder is None else check_run(folder)
        if folder is not None and not problems and run_var not in ("main",) and not run_var.startswith("filter_"):
            ref = done_folder(args.split, condition, "main")
            eq = compare(folder, ref, t0_only=True) if ref is not None else {"pass": False}
            if not eq["pass"]:
                problems.append(f"t = 0 not identical to main ({ref.name if ref else 'no main run'})")
        if secs > 2 * est:
            problems.append(f"took {secs / 60:.1f} min > 2x estimate {est / 60:.1f} min")
        status.append({"condition": condition, "variant": run_var, "state": "failed" if problems else "ok", "seconds": secs,
                       "folder": folder.name if folder else None, "problems": problems})
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
        if problems:
            say(f"HARD STOP after {condition} ({secs / 60:.1f} min): {problems}")
            sys.exit(1)
        say(f"done {condition} in {secs / 60:.1f} min -> {folder.name}")
    say("queue finished")


if __name__ == "__main__":
    main()
