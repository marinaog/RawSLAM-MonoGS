#!/usr/bin/env python3
"""Backfill results/results.csv's fps column from wandb.ai for rows whose run
only exists on the wandb cloud -- e.g. executed on a different machine, so its
wandb/run-*/ folder never landed in this repo's local wandb/ directory (see
build_results_csv.py's build_wandb_fps_index(), which only reads local run
folders).

Some older runs recorded Results.save_dir as a flat path with no per-scene
subdirectory ("results/datasets_rawslam/<exp>"), predating the current
per-scene layout ("results/datasets_rawslam/<scene>/<exp>") that
build_results_csv.py's directory scan expects -- both forms are tried when
matching a results.csv row to a remote run.

Requires the wandb Python package and an authenticated API key:
    WANDB_API_KEY=<key> python scripts/backfill_remote_fps.py [base_config ...]

With no arguments, targets every row in results.csv currently missing fps.
Pass one or more base_config values (e.g. srgb_l1) to restrict the scope --
useful since the full sweep has to page through every remote run (config
filters on nested keys aren't reliably queryable server-side via the wandb
API, so this walks the project's runs client-side instead).
"""
import csv
import os
import statistics
import sys
import tempfile
from collections import defaultdict

import wandb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_results_csv import ANSI_RE, FPS_RE, ROOT

RESULTS_CSV = ROOT / "results" / "results.csv"
PROJECT = "MonoGS"


def candidate_save_dirs(row):
    exp = row["experiment_folder"]
    scene = row["scene"]
    return {
        f"results/datasets_rawslam/{scene}/{exp}",  # current per-scene layout
        f"results/datasets_rawslam/{exp}",          # older flat layout
    }


def main():
    target_configs = set(sys.argv[1:]) or None

    with open(RESULTS_CSV) as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0].keys())

    # candidate save_dir string -> row (both candidates point at the same row)
    targets = {}
    n_target_rows = 0
    for row in rows:
        if row["fps"]:
            continue
        if target_configs and row["base_config"] not in target_configs:
            continue
        n_target_rows += 1
        for sd in candidate_save_dirs(row):
            targets[sd] = row

    if not targets:
        print("Nothing to fetch -- no rows missing fps for the given scope.")
        return

    print(f"{n_target_rows} row(s) missing fps in scope; scanning wandb.ai...")

    api = wandb.Api()
    entity = api.default_entity
    runs = api.runs(f"{entity}/{PROJECT}", order="+created_at", per_page=200)

    # A row can have multiple distinct wandb runs behind it -- the same
    # experiment slot re-run more than once on the source machine (each
    # overwriting the previous run's output folder), and/or matched via both
    # the flat and per-scene save_dir forms of candidate_save_dirs(). Collect
    # every candidate per *row* (not per save_dir string -- a flat/nested pair
    # pointing at the same row must share one outlier-rejection pool, or a
    # single-candidate nested match can't be checked against its siblings and
    # slips through unfiltered) before picking one, so obviously broken runs
    # can be filtered out below instead of silently winning just for being
    # the last one logged.
    row_candidates = defaultdict(list)  # id(row) -> [(created_at, state, run_id, fps), ...]
    checked = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        for run in runs:
            checked += 1
            save_dir = (run.config.get("Results") or {}).get("save_dir")
            row = targets.get(save_dir)
            if row is None:
                continue
            try:
                f = run.file("output.log")
                local = f.download(root=tmpdir, replace=True)
                text = ANSI_RE.sub("", local.read())
                local.close()
            except Exception as e:
                print(f"  ! {run.id} ({save_dir}): {e}")
                continue
            matches = FPS_RE.findall(text)
            if not matches:
                continue
            row_candidates[id(row)].append((run.created_at, run.state, run.id, float(matches[-1]), save_dir))

    found = 0
    for cands in row_candidates.values():
        row = targets[cands[0][4]]
        fps_vals = [c[3] for c in cands]
        median = statistics.median(fps_vals)
        # A run that crashed almost immediately (or otherwise measured a
        # wildly different elapsed time for the same frame count) reports a
        # "Total FPS" nowhere near its siblings -- e.g. two 2026-04-20 remote
        # runs for candles_srgb_l1{,_2} clocked ~460s instead of the ~2000s
        # every other matching run took to cover the same 2100 frames, giving
        # ~6.9 fps against a ~1.1-1.2 fps cluster. Reject anything outside
        # [0.5x, 2x] the group median rather than trusting run state alone
        # (one of those two was actually marked "finished", not "failed").
        inliers = [c for c in cands if len(cands) == 1 or median * 0.5 <= c[3] <= median * 2.0]
        if not inliers:
            inliers = cands
        inliers.sort(key=lambda c: c[0])  # ascending by created_at
        chosen = inliers[-1]
        n_outliers = len(cands) - len(inliers)
        note = f"  ({n_outliers} outlier run(s) excluded, e.g. {min(fps_vals):.2f}-{max(fps_vals):.2f} range)" if n_outliers else ""
        row["fps"] = chosen[3]
        found += 1
        print(f"  {row['scene']}/{row['experiment_folder']} <- run {chosen[2]} ({chosen[1]}, {len(cands)} candidate(s)): {chosen[3]:.4f} fps{note}")

    print(f"Checked {checked} remote run(s); filled {found} fps value(s) "
          f"across {n_target_rows} targeted row(s).")

    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Updated {RESULTS_CSV}")


if __name__ == "__main__":
    main()
