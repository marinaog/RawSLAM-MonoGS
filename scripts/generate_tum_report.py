#!/usr/bin/env python3
"""Compare baseline LDR vs. LDR + log-reparam. + L1-Reinhard across the three
TUM RGB-D scenes.

Scans results/datasets_tum/<scene>/<exp_dir>/ directly (results.csv only
covers results/datasets_rawslam, so TUM runs aren't in it) and classifies
each run's config.yml into one of two groups:
    baseline  -- srgb, plain l1 loss (no Training.loss key, or "l1"), no logexp
    logparam_reinhard -- srgb, loss=l1_reinhard, use_logexp=true, no
                          perceptual transform / SSIM term, with
                          use_grad_weight=max_grad_weight (the "O" config in
                          generate_config_report.py's taxonomy)

Writes a LaTeX table (ATE RMSE in cm, one column per scene plus a Mean
column) to:
    results/table_tum.txt
Writes a second LaTeX table (rendering metrics -- PSNR/SSIM/LPIPS, one row per
(scene, config) pair, scene spanning its two config rows via \\multirow) to:
    results/table_rend_tum.txt

Usage:
    python scripts/generate_tum_report.py
"""

import os

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(ROOT, "results", "datasets_tum")
TABLE_TXT = os.path.join(ROOT, "results", "table_tum.txt")
TABLE_REND_TXT = os.path.join(ROOT, "results", "table_rend_tum.txt")

CONFIGS = ["baseline", "logparam_reinhard"]
CONFIG_LABELS = {
    "baseline": "Baseline",
    "logparam_reinhard": "Ours",
}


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


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_json(path):
    if not os.path.exists(path):
        return {}
    import json
    with open(path) as f:
        return json.load(f)


def classify(cfg):
    color_space = "raw" if get(cfg, "Dataset", "raw", default=False) else "srgb"
    if color_space != "srgb":
        return None
    loss = get(cfg, "Training", "loss", default="")
    use_logexp = bool(get(cfg, "pipeline_params", "use_logexp", default=False))
    use_perceptual = bool(get(cfg, "Training", "use_perceptual_transform", default=False))
    use_ssim_specified = has_key(cfg, "Training", "use_ssim")
    grad_weight_raw = get(cfg, "Training", "use_grad_weight", default=None)

    plain_l1 = loss in ("", "l1")
    if plain_l1 and not use_logexp:
        return "baseline"
    if (
        loss == "l1_reinhard" and use_logexp and grad_weight_raw == "max_grad_weight"
        and not use_perceptual and not use_ssim_specified
    ):
        return "logparam_reinhard"
    return None


def collect_runs(scenes):
    rows = []
    for scene in scenes:
        scene_dir = os.path.join(DATASETS_DIR, scene)
        for exp_name in sorted(os.listdir(scene_dir)):
            exp_dir = os.path.join(scene_dir, exp_name)
            if not os.path.isdir(exp_dir) or exp_name == "experiments":
                continue
            config_path = os.path.join(exp_dir, "config.yml")
            if not os.path.exists(config_path):
                continue
            cfg = load_yaml(config_path)
            group = classify(cfg)
            if group is None:
                continue
            ate_path = os.path.join(exp_dir, "ate_rmse.txt")
            ate_rmse = None
            if os.path.exists(ate_path):
                with open(ate_path) as f:
                    ate_rmse = float(f.read().strip())
            recon = load_json(os.path.join(exp_dir, "psnr", "after_opt", "final_result.json"))
            rows.append({
                "scene": scene,
                "group": group,
                "ate_rmse_cm": ate_rmse * 100 if ate_rmse is not None else None,
                "psnr": recon.get("mean_psnr"),
                "ssim": recon.get("mean_ssim"),
                "lpips": recon.get("mean_lpips"),
            })
    return pd.DataFrame(rows)


def aggregate(df, scenes):
    results = {}
    for group in CONFIGS:
        sub_group = df[df.group == group]
        row = {}
        for scene in scenes:
            vals = sub_group[sub_group.scene == scene]["ate_rmse_cm"].dropna()
            row[scene] = vals.mean() if len(vals) else None
        scene_vals = pd.Series([row[s] for s in scenes if row[s] is not None], dtype=float)
        row["mean"] = scene_vals.mean() if len(scene_vals) else None
        results[group] = row
    return results


def aggregate_rend(df, scenes):
    """Like aggregate(), but for the rendering metrics (PSNR/SSIM/LPIPS) instead
    of ATE -- kept separate so it doesn't disturb aggregate()'s existing shape
    (scalar per scene, plus a "mean" key) that build_latex_table()/table_tum.txt
    already rely on."""
    results = {}
    for group in CONFIGS:
        sub_group = df[df.group == group]
        row = {}
        for scene in scenes:
            s = sub_group[sub_group.scene == scene]
            row[scene] = {field: s[field].dropna().mean() if len(s[field].dropna()) else None
                          for field in ("psnr", "ssim", "lpips")}
        results[group] = row
    return results


def fmt(val, decimals=2):
    return f"{val:.{decimals}f}" if val is not None else "---"


def scene_latex_label(scene_label):
    return scene_label.replace("_", r"\_")


def build_latex_table(results, scenes, scene_labels):
    col_spec = "l" + "c" * len(scenes) + "|c"
    header_cells = [scene_latex_label(scene_labels[s]) for s in scenes] + [r"\textbf{Mean}"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        r"Config & " + " & ".join(header_cells) + r" \\ \midrule",
    ]
    for group in CONFIGS:
        row = results[group]
        cells = [fmt(row[s]) for s in scenes] + [fmt(row["mean"])]
        lines.append(CONFIG_LABELS[group] + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{ATE RMSE $\downarrow$ (cm) on TUM RGB-D. Note that in both cases images are in LDR.}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def build_rend_latex_table(rend_results, scenes, scene_labels):
    lines = [
        r"% Requires \usepackage{multirow} (for \multirow) in the preamble.",
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Scene & Config & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\ \midrule",
    ]
    for i, scene in enumerate(scenes):
        for j, group in enumerate(CONFIGS):
            row = rend_results[group][scene]
            label_cell = r"\multirow{2}{*}{%s}" % scene_latex_label(scene_labels[scene]) if j == 0 else ""
            cells = [fmt(row["psnr"], 2), fmt(row["ssim"], 3), fmt(row["lpips"], 3)]
            lines.append(label_cell + " & " + CONFIG_LABELS[group] + " & " + " & ".join(cells) + r" \\")
        if i < len(scenes) - 1:
            lines.append(r"\cmidrule(l){1-5}")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Rendering metrics on TUM RGB-D: Baseline vs. Ours (log-reparam. + L1-Reinhard). Both are LDR.}",
        r"\label{tab:rend_tum}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main():
    scenes = sorted(
        d for d in os.listdir(DATASETS_DIR) if os.path.isdir(os.path.join(DATASETS_DIR, d))
    )
    scene_labels = {s: s.replace("rgbd_dataset_", "") for s in scenes}

    df = collect_runs(scenes)
    results = aggregate(df, scenes)
    text = build_latex_table(results, scenes, scene_labels)

    with open(TABLE_TXT, "w") as f:
        f.write(text)

    print(text)
    print(f"Wrote {TABLE_TXT}")

    rend_results = aggregate_rend(df, scenes)
    rend_text = build_rend_latex_table(rend_results, scenes, scene_labels)

    with open(TABLE_REND_TXT, "w") as f:
        f.write(rend_text)

    print(rend_text)
    print(f"Wrote {TABLE_REND_TXT}")


if __name__ == "__main__":
    main()
