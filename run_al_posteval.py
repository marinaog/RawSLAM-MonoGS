#!/usr/bin/env python3
"""Backfill PSNR-mu and depth_l1 (and refresh PSNR/SSIM/LPIPS along the way) for
runs recorded in results/results.csv, by re-running post_evaluation.py against
each run's saved point cloud + estimated keyframe poses.

Runs trained before PSNR-mu/depth_l1 existed (see
gaussian_splatting/utils/image_utils.py) never wrote mean_psnr_mu/depth_l1 into
their psnr/after_opt/final_result.json. By default this script only touches
HDR/raw runs (color_space == "raw") to backfill mean_psnr_mu, since that metric
has no LDR/srgb counterpart (no linear-HDR domain to compute it over) -- pass
--include-ldr to also backfill depth_l1 (which is color-space-agnostic) for
LDR/srgb runs. Runs that already have the relevant metric are skipped unless
--force is given.

Each run is a fresh `post_evaluation.py` subprocess -- same pattern runall.py uses
for training runs -- so GPU memory/CUDA state never accumulates across the batch,
and a crash in one run doesn't take down the rest.

Usage:
    python run_al_posteval.py                # backfill every HDR run missing mean_psnr_mu
    python run_al_posteval.py --include-ldr   # also backfill depth_l1 for LDR/srgb runs
    python run_al_posteval.py --dry-run       # list what would run, do nothing
    python run_al_posteval.py --limit 5       # only process the first 5 (testing)
    python run_al_posteval.py --force         # re-run even if already backfilled
    python run_al_posteval.py --ablation-only # only configs A/B/C/D/F/I/R, i.e. the
                                               # HDR side of results/table_ablation_latex.txt
    python run_al_posteval.py --configs A,R   # only the configs table_results.txt needs
                                               # on the HDR side (Vanilla HDR, Ours (HDR))
"""
import argparse
import json
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scripts.generate_config_report import ABLATION_ROWS, CONFIG_DESC, SSIM_WEIGHT_ROWS, build_masks

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")

# HDR config keys that appear in table_ablation_latex.txt (both blocks' hdr_key,
# ABLATION_ROWS/SSIM_WEIGHT_ROWS row index 3): A, B, C, D, F, I, R.
ABLATION_HDR_CONFIGS = sorted({row[3] for row in ABLATION_ROWS + SSIM_WEIGHT_ROWS})


def already_backfilled(scene, experiment_folder, raw):
    """HDR/raw runs are considered done once both mean_psnr_mu and depth_l1 are
    present (a run backfilled before depth_l1 existed has mean_psnr_mu but not
    depth_l1, and still needs re-processing). LDR/srgb runs -- only ever touched
    with --include-ldr -- are considered done once depth_l1 is present, since they
    have no mean_psnr_mu to check."""
    path = os.path.join(
        ROOT, "results", "datasets_rawslam", scene, experiment_folder,
        "psnr", "after_opt", "final_result.json",
    )
    if not os.path.exists(path):
        return False
    with open(path) as f:
        data = json.load(f)
    return ("mean_psnr_mu" in data and "depth_l1" in data) if raw else ("depth_l1" in data)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N runs.")
    parser.add_argument("--dry-run", action="store_true", help="List the runs that would be processed, without running anything.")
    parser.add_argument("--force", action="store_true", help="Re-run even if the relevant metric is already present.")
    parser.add_argument(
        "--include-ldr", action="store_true",
        help="Also process LDR/srgb runs, to backfill depth_l1 for them (mean_psnr_mu "
             "still only applies to HDR/raw runs -- see module docstring).",
    )
    parser.add_argument(
        "--ablation-only", action="store_true",
        help=f"Only process runs for the HDR configs used in results/table_ablation_latex.txt "
             f"({', '.join(ABLATION_HDR_CONFIGS)}), instead of every HDR/raw run. Combined with "
             f"--include-ldr, the LDR side is not restricted -- --ablation-only only names HDR configs.",
    )
    parser.add_argument(
        "--configs", type=str, default=None,
        help="Comma-separated CONFIG_DESC keys (e.g. 'A,R') to restrict to, instead of "
             "every HDR/raw run -- e.g. table_results.txt's HDR rows only need A (Vanilla "
             "HDR) and R (Ours (HDR)). Combines with --ablation-only/--include-ldr as an "
             "additional AND filter, not a replacement for them.",
    )
    args = parser.parse_args()

    df = pd.read_csv(RESULTS_CSV)

    if args.ablation_only:
        masks = build_masks(df)
        keep = pd.Series(False, index=df.index)
        for key in ABLATION_HDR_CONFIGS:
            keep |= masks[key]
        df = df[keep]
        print(f"--ablation-only: restricting to configs {ABLATION_HDR_CONFIGS}")

    if args.configs:
        keys = [k.strip() for k in args.configs.split(",") if k.strip()]
        unknown = [k for k in keys if k not in CONFIG_DESC]
        if unknown:
            parser.error(f"Unknown config key(s): {', '.join(unknown)}. Valid keys: {', '.join(sorted(CONFIG_DESC))}")
        masks = build_masks(df)
        keep = pd.Series(False, index=df.index)
        for key in keys:
            keep |= masks[key]
        df = df[keep]
        print(f"--configs: restricting to configs {keys}")

    if not args.include_ldr:
        df = df[df.color_space == "raw"]
    runs = (
        df[["scene", "experiment_folder", "color_space"]]
        .drop_duplicates()
        .sort_values(["scene", "experiment_folder"])
    )

    # Legacy baseline rows (build_results_csv.py's BASELINE_DATA, always srgb) predate
    # the results/datasets_rawslam layout -- no on-disk run directory, so post_evaluation.py
    # can't re-evaluate them (no saved point cloud/poses to load). Only surfaces once
    # --include-ldr pulls srgb rows in; harmless to skip on the raw-only default path too.
    has_run_dir = runs.apply(
        lambda r: os.path.isdir(os.path.join(ROOT, "results", "datasets_rawslam", r.scene, r.experiment_folder)),
        axis=1,
    )
    n_no_dir = int((~has_run_dir).sum())
    if n_no_dir:
        print(f"Skipping {n_no_dir} run(s) with no on-disk run directory (legacy baseline rows).")
    runs = runs[has_run_dir]

    if not args.force:
        already_done = runs.apply(
            lambda r: already_backfilled(r.scene, r.experiment_folder, r.color_space == "raw"), axis=1
        )
        runs = runs[~already_done]

    if args.limit:
        runs = runs.head(args.limit)

    label = "run(s)" if args.include_ldr else "HDR/raw run(s)"
    print(f"{len(runs)} {label} to evaluate")
    if args.dry_run:
        for _, row in runs.iterrows():
            print(f"  {row.experiment_folder}")
        return

    done, skipped, failed = [], [], []
    for i, (_, row) in enumerate(runs.iterrows(), 1):
        experiment_folder = row.experiment_folder
        print(f"\n=== [{i}/{len(runs)}] {experiment_folder} ===")
        result = subprocess.run(
            [sys.executable, "post_evaluation.py", "--scene", experiment_folder],
            cwd=ROOT,
        )
        if result.returncode == 0:
            done.append(experiment_folder)
        elif result.returncode == 2:
            # post_evaluation.py's own signal for "never finished training, nothing
            # to evaluate" (no final point cloud / trajectory) -- not a real failure.
            skipped.append(experiment_folder)
        else:
            print(f"FAILED (exit {result.returncode}): {experiment_folder}")
            failed.append(experiment_folder)

    print("\n=== Summary ===")
    print(f"Succeeded: {len(done)}")
    print(f"Skipped (run never finished training): {len(skipped)}")
    print(f"Failed: {len(failed)}")
    for f in failed:
        print(f"  {f}")


if __name__ == "__main__":
    main()
