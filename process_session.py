#!/usr/bin/env python3
"""Extract ride-relative features and audit the v3 e-scooter dataset."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy

from audit import dataset, identify, timing_summary
from metrics import inventory, compare
from feature_extraction import (SessionSpec, discover_sessions, load_session_data,
                                build_aligned_feature_table)

META = {"participant_id", "condition", "timing_status", "ratings_used",
        "window_start_ns", "window_end_ns", "window_length_seconds",
        "step_size_seconds", "stress_label"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True, help="v3 ZIP, raw_data or its parent")
    p.add_argument("--output-dir", type=Path, required=True, help="New or empty directory outside the data")
    p.add_argument("--participant-id")
    p.add_argument("--condition", choices=("roadway", "sidewalk"))
    p.add_argument("--all-sessions", action="store_true")
    p.add_argument("--include-provisional", action="store_true",
                   help="Also calculate rating means for the four provisional rides")
    p.add_argument("--verify-v3", action="store_true",
                   help="Check the entire release against the ZIP hash, coverage and default grid")
    p.add_argument("--window-length", type=int, default=60, help="Seconds")
    p.add_argument("--step-size", type=int, default=1, help="Seconds")
    p.add_argument("--workers", type=int, default=1, help="Number of concurrent rides")
    a = p.parse_args(argv)
    if min(a.workers, a.window_length, a.step_size) <= 0:
        p.error("Workers, window length and step size must be positive.")
    if a.verify_v3:
        a.all_sessions = True
        if (a.window_length, a.step_size) != (60, 1):
            p.error("--verify-v3 uses 60-second windows and a one-second step.")
    if a.all_sessions and (a.participant_id or a.condition):
        p.error("Choose one ride or all rides.")
    if not a.all_sessions and not (a.participant_id and a.condition):
        p.error("Supply --all-sessions or both --participant-id and --condition.")
    return a


def process(job):
    """Process one ride in isolation, including a ride with no annotation file."""
    args, record = job
    pid, cond = record["participant_id"], record["condition"]
    state = record["timing_status"]
    use = state == "reconstructed" or (state == "provisional" and args.include_provisional)
    row = dict(record, status="error", windows=0, unlabeled=0, ratings_used=int(use))
    try:
        with dataset(args.dataset_root) as root:
            spec = SessionSpec(root, pid, cond)
            inventory(spec, row)
            data = load_session_data(spec, row)
            table = build_aligned_feature_table(
                spec, args.window_length, args.step_size, data=data, timing=record,
                include_provisional=args.include_provisional)
        row["windows"] = len(table)
        row["unlabeled"] = int(table["stress_label"].isna().sum())
        row["features_with_values"] = "|".join(
            k for k in table if k not in META and table[k].notna().any())
        if table.empty:
            row["status"] = "no_full_window"
            return row
        if not use and row["unlabeled"] != len(table):
            raise ValueError("A suppressed rating reached the output")
        if not row["features_with_values"]:
            row["status"] = "no_features"
        elif use and row["unlabeled"] == len(table):
            row["status"] = "no_ratings_in_windows"
        else:
            row["status"] = "ok"
        target = args.output_dir / f"{pid}_{cond}_aligned_features.csv"
        tmp = target.with_suffix(".tmp")
        table.to_csv(tmp, index=False, mode="x")
        tmp.replace(target)
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    return row


def report_results(rows, source, args):
    valid = [r for r in rows if r["status"] == "ok"]
    labeled = [r for r in valid if r["windows"] > r["unlabeled"]]
    ok = len(valid) == len(rows)
    report = {
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
        "window_seconds": args.window_length, "step_seconds": args.step_size,
        "include_provisional": args.include_provisional,
        "sessions": len(rows), "status_counts": dict(Counter(r["status"] for r in rows)),
        "windows": sum(r["windows"] for r in valid),
        "labeled_windows": sum(r["windows"] - r["unlabeled"] for r in valid),
        "unlabeled_windows": sum(r["unlabeled"] for r in valid),
        "labeled_rides": len(labeled),
        "labeled_participants": len({r["participant_id"] for r in labeled}),
        "pipeline_ok": ok, "v3_result": "NOT_REQUESTED",
    }
    if args.verify_v3:
        report["source"] = identify(source)
        checks = report["checks"] = compare(rows)
        expected = {"windows": 72861, "labeled_windows": 62666 if args.include_provisional else 58332,
                    "labeled_rides": 65 if args.include_provisional else 61,
                    "labeled_participants": 37 if args.include_provisional else 36}
        for key, value in expected.items():
            checks["observed"][key] = report[key]
            checks["expected"][key] = value
            if report[key] != value:
                checks["mismatches"].append(key)
        if not ok or checks["mismatches"] or report["source"]["archive_matches"] is False:
            report["v3_result"] = "REVIEW_REQUIRED"
        elif report["source"]["archive_matches"] is None:
            report["v3_result"] = "METRICS_MATCH_ARCHIVE_UNCONFIRMED"
        else:
            report["v3_result"] = "MATCH"
        ok = report["v3_result"] == "MATCH"
    (args.output_dir / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Processed {len(valid)}/{len(rows)} rides. Labeled windows: {report['labeled_windows']}. "
          f"Release check: {report['v3_result']}.")
    return 0 if ok else 1


def run(args):
    source = args.dataset_root = args.dataset_root.resolve()
    out = args.output_dir = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Output directory must be new or empty")
    if source.is_dir():
        root = source.parent if source.name == "raw_data" else source
        if out.is_relative_to(root):
            raise ValueError("Keep output outside the dataset directory")
    with dataset(source) as root:
        timing = timing_summary(root)
        discovered = discover_sessions(root)
        if not timing or sorted(timing) != discovered:
            raise ValueError("The ride folders and timing summary do not match")
    keys = discovered if args.all_sessions else [(args.participant_id, args.condition)]
    if any(key not in timing for key in keys):
        raise ValueError("Requested ride was not found")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(args, timing[key]) for key in keys]
    pool = ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) if args.workers > 1 else None
    rows = []
    try:
        results = pool.map(process, jobs) if pool else map(process, jobs)
        for i, row in enumerate(results, 1):
            rows.append(row)
            print(f"[{i}/{len(jobs)}] {row['status']}  windows={row['windows']}  "
                  f"missing ratings={row['unlabeled']}", flush=True)
    finally:
        if pool:
            pool.shutdown()
    with (out / "session_audit.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    return report_results(rows, source, args)


def main(argv=None):
    try:
        return run(parse_args(argv))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
