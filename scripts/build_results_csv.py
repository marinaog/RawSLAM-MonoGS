#!/usr/bin/env python3
"""Build results/results.csv: one row per experiment run under
results/datasets_rawslam (excluding "experiments" subfolders), combining the
saved config.yml with the reconstruction/ATE metrics of that run.

Usage:
    python scripts/build_results_csv.py
"""

import csv
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "results" / "datasets_rawslam"
OUT_CSV = ROOT / "results" / "results.csv"
WANDB_DIR = ROOT / "wandb"

# slam.py never writes System FPS to disk under results/ (see utils/eval_utils.py --
# only psnr/ssim/lpips make it into final_result.json); it only Log()s "Total FPS"
# to stdout, tagged "Eval". wandb captures that stdout into files/output.log for
# every run, so that's the only place it survives.
FPS_RE = re.compile(r"Total FPS\s+([0-9eE.+-]+)")
RUN_TIMESTAMP_RE = re.compile(r"\d{8}_\d{6}")
# output.log is a raw capture of rich's console output, so "Total FPS" and the
# number are separated by a raw ANSI color-code escape sequence (e.g.
# "\x1b[1;36m"), not just whitespace -- strip those before matching FPS_RE.
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

# Baseline runs: srgb, loss=l1, use_logexp=False, use_grad_weight=False, use_ssim=True.
# These predate the current results/datasets_rawslam layout (no config.yml/psnr folder
# on disk to scan), so the (run_index, ate_rmse, psnr, ssim, lpips) tuples are recorded
# here directly rather than parsed from files.
BASELINE_CONFIG = "baseline_srgb_l1_ssimTrue"
BASELINE_DATA = {
    "cabin": [
        (1, 0.1867440803, 20.27728969, 0.5940317953, 0.520731027),
        (2, 0.253649874, 19.63160798, 0.5818473822, 0.5692346371),
        (3, 0.2663776004, 19.72884453, 0.5812098801, 0.5304574644),
    ],
    "bottles": [
        (1, 0.5111235215, 16.69837904, 0.4672360754, 0.6375319579),
        (2, 0.5583666003, 15.38445618, 0.4358007707, 0.7379789859),
        (3, 0.6265360975, 16.27982875, 0.4569626033, 0.6819287441),
    ],
    "boxes": [
        (1, 0.3448, 20.519, 0.6086, 0.4045),
        (2, 0.6277210497, 20.36310742, 0.602057932, 0.4853927863),
        (3, 0.4765584418, 19.28996362, 0.564428723, 0.5420664698),
    ],
    "christmas": [
        (1, 0.4183621548, 18.06773051, 0.37852935, 0.5562418863),
        (2, 0.4182653442, 19.11825007, 0.4122024177, 0.4846740848),
        (3, 0.3263134674, 18.78429535, 0.4026616619, 0.5385842366),
    ],
    "coffee": [
        (1, 0.7220505523, 17.20736981, 0.4606927864, 0.6594788021),
        (3, 0.6449261117, 16.8755291, 0.4446118562, 0.6710555876),
        (4, 0.5539780884, 16.61524099, 0.4462293251, 0.69327613),
    ],
    "small_city": [
        (1, 1.156184527, 18.2654973, 0.4864527057, 0.6024038525),
        (2, 0.8044556054, 18.03279996, 0.4863044794, 0.6559763567),
        (3, 0.7277137951, 19.06799108, 0.509786341, 0.5351206445),
    ],
    "nerdy_robot": [
        (1, 1.169690929, 17.77107752, 0.5609684908, 0.5769567718),
        (2, 1.155668597, 17.60559813, 0.5484497196, 0.59042738),
        (3, 0.9134070095, 17.80458705, 0.5626022779, 0.5850763341),
    ],
    "kitchen": [
        (1, 0.3945, 19.461, 0.3041, 0.6809),
        (2, 0.1495, 21.742, 0.3622, 0.5443),
        (3, 0.5677, 19.302, 0.3041, 0.7099),
    ],
    "candles": [
        (1, 0.7803148328, 18.93094237, 0.4416144996, 0.5838202882),
        (2, 0.4248315218, 18.13478515, 0.4276821584, 0.6278282212),
        (3, 1.149788961, 17.88091953, 0.4268099623, 0.6454687652),
    ],
    "coat_rack": [
        (1, 0.5599, 17.329, 0.5476, 0.4451),
        (2, 0.5598, 15.574, 0.4592, 0.5115),
        (3, 0.7101, 15.867, 0.4806, 0.4994),
    ],
}


def base_config_and_run(scene: str, exp_name: str):
    prefix = f"{scene}_"
    rest = exp_name[len(prefix):]
    parts = rest.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0], int(parts[1])
    return rest, 1


def load_yaml(path: Path):
    with open(path) as f:
        return yaml.safe_load(f)


def get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def has_key(d, *keys):
    for k in keys[:-1]:
        if not isinstance(d, dict) or k not in d:
            return False
        d = d[k]
    return isinstance(d, dict) and keys[-1] in d


def load_json(path: Path):
    if not path.exists():
        return {}
    import json
    with open(path) as f:
        return json.load(f)


def build_wandb_fps_index():
    """Map each run's results/ save dir (relative to ROOT, e.g.
    "results/datasets_rawslam/kitchen/kitchen_raw_l1_2") to the "Total FPS" value
    logged in its wandb run folder.

    slam.py passes the full training config -- including the just-computed
    Results.save_dir -- to wandb.init(config=...), so every wandb run's saved
    files/config.yaml records exactly which results/ folder it belongs to. That's
    the join key back to the rows scanned in main(), since results/ itself never
    stores FPS (see FPS_RE comment above).

    Runs are processed oldest-to-newest (by the timestamp embedded in the run
    folder name, not folder-name string order -- "offline-run-..." vs "run-..."
    sort differently otherwise), so a later duplicate run against the same
    save_dir (e.g. a resumed run after a crash) overwrites an earlier one only
    when it actually reached the FPS line; a crashed rerun with no FPS never
    clobbers a good earlier value.
    """
    index = {}
    if not WANDB_DIR.exists():
        return index

    def sort_key(run_dir):
        m = RUN_TIMESTAMP_RE.search(run_dir.name)
        return m.group(0) if m else run_dir.name

    run_dirs = sorted(
        list(WANDB_DIR.glob("run-*")) + list(WANDB_DIR.glob("offline-run-*")),
        key=sort_key,
    )
    for run_dir in run_dirs:
        config_path = run_dir / "files" / "config.yaml"
        output_log_path = run_dir / "files" / "output.log"
        if not config_path.exists() or not output_log_path.exists():
            continue
        save_dir = get(load_yaml(config_path), "Results", "value", "save_dir")
        if not save_dir:
            continue
        text = ANSI_RE.sub("", output_log_path.read_text(errors="replace"))
        matches = FPS_RE.findall(text)
        if not matches:
            continue
        index[save_dir] = float(matches[-1])
    return index


def build_baseline_rows():
    rows = []
    for scene, runs in BASELINE_DATA.items():
        for run_index, ate_rmse, psnr, ssim, lpips in runs:
            rows.append({
                "scene": scene,
                "base_config": BASELINE_CONFIG,
                "run_index": run_index,
                "experiment_folder": f"{scene}_{BASELINE_CONFIG}_{run_index}",
                "color_space": "srgb",
                "loss": "l1",
                "use_logexp": False,
                "use_perceptual_transform": False,
                "use_grad_weight": False,
                "grad_weight_type": "",
                "use_ssim_specified": True,
                "use_ssim": True,
                "use_mlp": False,
                "feature_lr": "",
                "ate_rmse": ate_rmse,
                "psnr": psnr,
                "ssim": ssim,
                "lpips": lpips,
                "psnr_raw": "",
                "psnr_mu": "",
                "depth_l1": "",
                "fps": "",
                "is_short": False,
            })
    return rows


def _scan_exp_dirs(scene_dir: Path):
    """Yield (scene_name, exp_dir) for all run directories directly under a scene.

    Deliberately excludes the "experiments/" subfolder: several of those nested
    runs happen to share a name with a top-level run (same scene, same base
    config name) despite being a distinct run with different results, which
    made results.csv ambiguous -- two rows with an identical experiment_folder.
    """
    scene = scene_dir.name
    for exp_dir in sorted(scene_dir.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name == "experiments":
            continue
        yield scene, exp_dir


def main():
    fps_index = build_wandb_fps_index()

    rows = []
    for scene_dir in sorted(DATASETS_DIR.iterdir()):
        if not scene_dir.is_dir():
            continue
        for scene, exp_dir in _scan_exp_dirs(scene_dir):
            config_path = exp_dir / "config.yml"
            if not config_path.exists():
                continue
            cfg = load_yaml(config_path)

            color_space = "raw" if get(cfg, "Dataset", "raw", default=False) else "srgb"
            loss = get(cfg, "Training", "loss", default="")
            use_logexp = bool(get(cfg, "pipeline_params", "use_logexp", default=False))
            use_perceptual = bool(get(cfg, "Training", "use_perceptual_transform", default=False))

            grad_weight_raw = get(cfg, "Training", "use_grad_weight", default=None)
            use_grad_weight = grad_weight_raw is not None and grad_weight_raw is not False
            grad_weight_type = grad_weight_raw if isinstance(grad_weight_raw, str) else ("true" if grad_weight_raw else "")

            use_ssim_specified = has_key(cfg, "Training", "use_ssim")
            use_ssim = bool(get(cfg, "Training", "use_ssim", default=False))

            use_mlp = bool(get(cfg, "pipeline_params", "use_mlp", default=False))

            # slam.py truncates the sequence to a short excerpt (Dataset.short:
            # [start, end], see save_dir_base's "short_{start}_{end}{scene}..."
            # naming) when this key is set -- a much easier tracking/reconstruction
            # problem than the full sequence, so these runs must not be pooled
            # into the same per-scene mean as full-sequence runs.
            is_short = bool(get(cfg, "Dataset", "short", default=None))

            feature_lr = get(cfg, "opt_params", "feature_lr", default="")

            base_config, run_index = base_config_and_run(scene, exp_dir.name)

            recon = load_json(exp_dir / "psnr" / "after_opt" / "final_result.json")
            stats = load_json(exp_dir / "plot" / "stats_final.json")
            fps = fps_index.get(str(exp_dir.relative_to(ROOT)), "")

            rows.append({
                "scene": scene,
                "base_config": base_config,
                "run_index": run_index,
                "experiment_folder": exp_dir.name,
                "color_space": color_space,
                "loss": loss,
                "use_logexp": use_logexp,
                "use_perceptual_transform": use_perceptual,
                "use_grad_weight": use_grad_weight,
                "grad_weight_type": grad_weight_type,
                "use_ssim_specified": use_ssim_specified,
                "use_ssim": use_ssim,
                "use_mlp": use_mlp,
                "feature_lr": feature_lr,
                "ate_rmse": stats.get("rmse", ""),
                "psnr": recon.get("mean_psnr", ""),
                "ssim": recon.get("mean_ssim", ""),
                "lpips": recon.get("mean_lpips", ""),
                "psnr_raw": recon.get("mean_psnr_raw", ""),
                "psnr_mu": recon.get("mean_psnr_mu", ""),
                "depth_l1": recon.get("depth_l1", ""),
                "fps": fps,
                "is_short": is_short,
            })

    rows.extend(build_baseline_rows())

    fieldnames = [
        "scene", "base_config", "run_index", "experiment_folder",
        "color_space", "loss", "use_logexp", "use_perceptual_transform",
        "use_grad_weight", "grad_weight_type", "use_ssim_specified", "use_ssim",
        "use_mlp", "feature_lr", "ate_rmse", "psnr", "ssim", "lpips", "psnr_raw", "psnr_mu",
        "depth_l1", "fps", "is_short",
    ]

    rows.sort(key=lambda r: (r["scene"], r["base_config"], r["run_index"]))

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_CSV}")
    missing_recon = sum(1 for r in rows if r["psnr"] == "")
    missing_stats = sum(1 for r in rows if r["ate_rmse"] == "")
    missing_fps = sum(1 for r in rows if r["fps"] == "")
    n_short = sum(1 for r in rows if r["is_short"])
    print(f"Rows missing reconstruction metrics: {missing_recon}")
    print(f"Rows missing ate_rmse: {missing_stats}")
    print(f"Rows missing fps (no matching wandb run found): {missing_fps}")
    print(f"Short-sequence runs (is_short=True, excluded from generate_config_report.py's aggregate tables): {n_short}")


if __name__ == "__main__":
    main()
