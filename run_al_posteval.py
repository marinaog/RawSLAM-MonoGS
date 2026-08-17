#!/usr/bin/env python3
"""Backfill PSNR-mu (and refresh PSNR/SSIM/LPIPS/depth_l1) for every HDR/raw run
recorded in results/results.csv, by re-running post_evaluation.py against each
run's saved point cloud + estimated keyframe poses.

Runs trained before PSNR-mu existed (see gaussian_splatting/utils/image_utils.py)
never wrote mean_psnr_mu into their psnr/after_opt/final_result.json. This script
finds every HDR/raw experiment_folder in results/results.csv (color_space == "raw";
LDR/srgb runs are skipped, they have no linear-HDR domain to compute it over) and
re-evaluates it, skipping runs that already have the metric unless --force is given.

Each run is a fresh `post_evaluation.py` subprocess -- same pattern runall.py uses
for training runs -- so GPU memory/CUDA state never accumulates across the batch,
and a crash in one run doesn't take down the rest.

Usage:
    python run_al_posteval.py                # backfill every HDR run missing it
    python run_al_posteval.py --dry-run       # list what would run, do nothing
    python run_al_posteval.py --limit 5       # only process the first 5 (testing)
    python run_al_posteval.py --force         # re-run even if already backfilled
"""
import argparse
import json
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")


def has_psnr_mu(scene, experiment_folder):
    path = os.path.join(
        ROOT, "results", "datasets_rawslam", scene, experiment_folder,
        "psnr", "after_opt", "final_result.json",
    )
    if not os.path.exists(path):
        return False
    with open(path) as f:
        data = json.load(f)
    return "mean_psnr_mu" in data


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N runs.")
    parser.add_argument("--dry-run", action="store_true", help="List the runs that would be processed, without running anything.")
    parser.add_argument("--force", action="store_true", help="Re-run even if mean_psnr_mu is already present.")
    args = parser.parse_args()

    df = pd.read_csv(RESULTS_CSV)
    hdr_runs = (
        df[df.color_space == "raw"][["scene", "experiment_folder"]]
        .drop_duplicates()
        .sort_values(["scene", "experiment_folder"])
    )

    if not args.force:
        already_done = hdr_runs.apply(lambda r: has_psnr_mu(r.scene, r.experiment_folder), axis=1)
        hdr_runs = hdr_runs[~already_done]

    if args.limit:
        hdr_runs = hdr_runs.head(args.limit)

    print(f"{len(hdr_runs)} HDR/raw run(s) to evaluate")
    if args.dry_run:
        for _, row in hdr_runs.iterrows():
            print(f"  {row.experiment_folder}")
        return

    done, failed = [], []
    for i, (_, row) in enumerate(hdr_runs.iterrows(), 1):
        experiment_folder = row.experiment_folder
        print(f"\n=== [{i}/{len(hdr_runs)}] {experiment_folder} ===")
        result = subprocess.run(
            [sys.executable, "post_evaluation.py", "--scene", experiment_folder],
            cwd=ROOT,
        )
        if result.returncode == 0:
            done.append(experiment_folder)
        else:
            print(f"FAILED (exit {result.returncode}): {experiment_folder}")
            failed.append(experiment_folder)

    print("\n=== Summary ===")
    print(f"Succeeded: {len(done)}")
    print(f"Failed: {len(failed)}")
    for f in failed:
        print(f"  {f}")


if __name__ == "__main__":
    main()
