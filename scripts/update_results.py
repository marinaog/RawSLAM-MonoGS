#!/usr/bin/env python3
"""Refresh results/results.csv from whatever is currently on disk under
results/datasets_rawslam, then regenerate the report/tables from it.

Run this any time new experiment runs finish -- it rescans all run folders,
so newly completed runs are picked up automatically (nothing to configure).

Usage:
    python scripts/update_results.py
"""

import csv
from pathlib import Path

import build_results_csv
import generate_ablation_plot
import generate_config_report
import generate_fps_per_config

ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = ROOT / "results" / "results.csv"


def count_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for _ in csv.reader(f)) - 1


def main():
    before = count_rows(RESULTS_CSV)
    build_results_csv.main()
    after = count_rows(RESULTS_CSV)
    delta = after - before

    if delta > 0:
        print(f"-> {delta} new run(s) added to results.csv (total {after}).")
    elif delta < 0:
        print(f"-> {-delta} row(s) disappeared from results.csv (total {after}).")
    else:
        print(f"-> No new runs found (still {after} rows).")

    generate_config_report.main()
    generate_ablation_plot.main()
    generate_fps_per_config.main()


if __name__ == "__main__":
    main()
