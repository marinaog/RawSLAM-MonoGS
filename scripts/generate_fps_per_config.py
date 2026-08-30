#!/usr/bin/env python3
"""Generate results/fps_per_config.csv: mean System FPS per configuration
(base_config), averaged across scenes and runs.

Reads results/results.csv (built by build_results_csv.py, which sources the
"fps" column from local wandb run logs -- see build_wandb_fps_index() there).

Usage:
    python scripts/generate_fps_per_config.py
"""

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
OUT_CSV = os.path.join(ROOT, "results", "fps_per_config.csv")


def main():
    df = pd.read_csv(RESULTS_CSV)

    # Short-sequence runs track a much easier excerpt of the sequence (see
    # build_results_csv.py / generate_config_report.py) -- excluded from this
    # aggregate for the same reason they're excluded from the metric tables.
    if "is_short" in df.columns:
        df = df[~df["is_short"]]

    df = df.dropna(subset=["fps"])

    grouped = df.groupby("base_config")["fps"].agg(mean_fps="mean", std_fps="std", n="count")
    grouped["std_fps"] = grouped["std_fps"].fillna(0.0)
    grouped = grouped.reset_index().sort_values("base_config")

    grouped.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(grouped)} configuration(s) to {OUT_CSV}")


if __name__ == "__main__":
    main()
