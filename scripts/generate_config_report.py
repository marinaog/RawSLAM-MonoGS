#!/usr/bin/env python3
"""Generate ATE RMSE / PSNR tables (mean +/- std, one column per scene) for
configurations A-Q plus R/S (raw/srgb x loss x logexp x perceptual/ssim/grad-weight
variants, plus the color-MLP run E), and a run-count table.

Reads results/results.csv (built by build_results_csv.py) and writes:
    results/table_ate_rmse.csv
    results/table_psnr.csv
    results/table_ssim.csv
    results/table_lpips.csv
    results/table_psnr_mu.csv         (mu-law PSNR, mu=5000 -- HDR/raw configs only,
                                        blank for LDR/srgb; see build_results_csv.py)
    results/table_run_counts.csv
    results/table_ablation.csv        (2x2 L1-Reinhard x log-reparam ablation, LDR/HDR)
    results/table_ablation_latex.txt  (same ablation table, formatted as LaTeX)
    results/table_ablation_latex_per_scene.txt  (same ablation configs, ATE RMSE
                                                  broken out one column per scene,
                                                  HDR/LDR as row groups instead of
                                                  side-by-side column groups)
    results/table_results.txt  (headline comparison vs. SplaTAM/Gaussian SLAM plus
                                 our LDR/HDR configs, formatted as LaTeX, resizebox'd
                                 to fit a single column; a mu-PSNR column precedes
                                 PSNR, raw/HDR rows only, "-" for LDR rows; a Depth L1
                                 (cm) column trails LPIPS, both LDR and HDR rows, "-"
                                 until backfilled -- see run_al_posteval.py's
                                 --include-ldr flag)
    results/table_results_ate_across_models_per_scene.txt  (same row set as
                                 table_results.txt plus Droid-W/ORB-SLAM 2 (ATE-only,
                                 published numbers), ATE RMSE (cm) averaged across runs
                                 only -- not across scenes -- one column per scene;
                                 Droid-W and ORB-SLAM 2 are both excluded from the
                                 best-3 ranking/coloring, see
                                 RESULTS_ATE_PER_SCENE_UNRANKED_ROWS)
    results/table_results_rend_across_models_per_scene.txt  (Droid-W/SplaTAM/
                                 Gaussian SLAM/MonoGS/Ours (LDR) on the LDR side,
                                 Droid-W (HDR)/SplaTAM (HDR)/Gaussian SLAM (HDR)/
                                 Vanilla HDR/Ours (HDR) on the HDR side -- each side
                                 leads with the external methods, in the same order;
                                 PSNR/SSIM/LPIPS/Depth L1 (cm) per method (plus mu-PSNR
                                 for the HDR methods) averaged across runs only, one
                                 column per scene)
    results/table_ate_across_models_latex.txt  (Model | Baseline | + Our module | Diff,
                                                  mean ATE RMSE (cm) across scenes/runs)
    results/table_psnr_across_models_latex.txt (Model | Baseline PSNR | + Our module
                                                  PSNR | + Our module mu-PSNR, mean
                                                  across scenes/runs; mu-PSNR only
                                                  defined for the raw/HDR config)
    results/report.html   (self-contained HTML report with all tables)

Usage:
    python scripts/generate_config_report.py
"""

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
REPORT_HTML = os.path.join(ROOT, "results", "report.html")

CONFIG_DESC = {
    # key: (color_space, loss, use_logexp, perc, ssim, gw)
    # use_logexp holds True/False, except for E where it holds the string "mlp"
    # (a per-Gaussian color MLP run: raw_l1_mlp.yaml, no logexp/perceptual/ssim key set).
    # RAW
    "A": ("raw",  "l1", False, "perc -", "ssim n/a", "gw -"),
    "B": ("raw",  "l1", True, "perc -", "ssim n/a", "gw -"),
    "C": ("raw",  "l1_reinhard", False, "perc -", "ssim -",   "gw -"),
    "D": ("raw",  "l1_reinhard", True,  "perc -", "ssim -",   "gw -"),
    "E": ("raw",  "l1", "mlp", "perc -", "ssim n/a", "gw -"),

    "F": ("raw",  "l1_reinhard", True,  "perc -", "ssim -",   "gw max"),
    "G": ("raw",  "l1_reinhard", True,  "perc +", "ssim n/a", "gw -"),
    "H": ("raw",  "l1_reinhard", True,  "perc +", "ssim -",   "gw max"),
    "I": ("raw",  "l1_reinhard", True,  "perc +", "ssim +",   "gw -"),
    "J": ("raw",  "l1_reinhard", True,  "perc +", "ssim +",   "gw max"),
    "R": ("raw",  "l1_reinhard", True,  "perc -", "ssim +",   "gw max"),
    "S": ("raw",  "l1_reinhard", True,  "perc -", "ssim +",   "gw -"),

    # LDR
    "K": ("srgb", "l1", False,  "",       "ssim n/a", "gw -"),
    "L": ("srgb", "l1", True,  "",       "ssim n/a", "gw -"),
    "M": ("srgb", "l1_reinhard", False, "",       "ssim n/a", "gw -"),
    "N": ("srgb", "l1_reinhard", True,  "",       "ssim n/a", "gw -"),

    "O": ("srgb", "l1_reinhard", True,  "",       "ssim n/a", "gw max"),
    "P": ("srgb", "l1_reinhard", True,  "",       "ssim -",   "gw -"),
    "Q": ("srgb", "l1_reinhard", True,  "",       "ssim -",   "gw max"),
    # Plain-l1 baselines (no reinhard tonemapping): raw_l1.yaml and logexp.yaml
}


def build_masks(df):
    base_logexp    = (df.loss == "l1_reinhard") & (df.use_logexp == True)   # noqa: E712
    base_nologexp  = (df.loss == "l1_reinhard") & (df.use_logexp == False)  # noqa: E712
    # Plain l1 (no reinhard tonemapping): older runs (e.g. raw_l1.yaml) carry no
    # Training.loss key at all, so df.loss is NaN; newer runs of the same config
    # (e.g. raw_l1_logexp) write it out explicitly as the string "l1". Both mean
    # the same plain-l1 loss. Excludes the unrelated "l1_rawnerf"/"rawnerf"/etc.
    # loss variants and the hardcoded baseline_srgb_l1_ssimTrue rows (those set
    # use_ssim explicitly and are filtered out below via use_ssim_specified).
    plain_l1 = df.loss.isna() | (df.loss == "l1")
    return {
        # A/B: plain l1 loss (no reinhard tonemapping), raw color space, per-Gaussian
        # color (not the MLP color head -- see E). raw_l1.yaml (no logexp) and its
        # logexp variant.
        "A": plain_l1 & (df.color_space == "raw") & (df.use_logexp == False)
                      & (df.use_perceptual_transform == False) & (df.use_mlp == False)
                      & (df.use_ssim_specified == False) & (df.use_grad_weight == False),
        "B": plain_l1 & (df.color_space == "raw") & (df.use_logexp == True)
                      & (df.use_perceptual_transform == False) & (df.use_mlp == False)
                      & (df.use_ssim_specified == False) & (df.use_grad_weight == False),
        # C/D: l1_reinhard, raw, no perceptual transform, no SSIM, no grad weight --
        # without vs. with logexp.
        "C": base_nologexp & (df.color_space == "raw") & (df.use_perceptual_transform == False)
                           & (df.use_ssim == False) & (df.use_grad_weight == False),
        "D": base_logexp & (df.color_space == "raw") & (df.use_perceptual_transform == False)
                         & (df.use_ssim == False) & (df.use_grad_weight == False),
        # E: color MLP head instead of per-Gaussian color (raw_l1_mlp.yaml). No
        # logexp/perceptual/ssim key set for these runs.
        "E": plain_l1 & (df.color_space == "raw") & (df.use_logexp == False)
                      & (df.use_mlp == True) & (df.use_grad_weight == False),
        "F": base_logexp & (df.color_space == "raw") & (df.use_perceptual_transform == False)
                         & (df.use_ssim == False) & (df.use_grad_weight == True)
                         & (df.grad_weight_type == "max_grad_weight"),
        # G: perceptual transform on, no grad weighting, use_ssim key absent
        # (raw_l1reinhardperc_logexp.yaml).
        "G": base_logexp & (df.color_space == "raw") & (df.use_perceptual_transform == True)
                         & (df.use_ssim_specified == False) & (df.use_grad_weight == False),
        "H": base_logexp & (df.color_space == "raw") & (df.use_perceptual_transform == True)
                         & (df.use_ssim == False) & (df.use_grad_weight == True)
                         & (df.grad_weight_type == "max_grad_weight"),
        "I": base_logexp & (df.color_space == "raw") & (df.use_perceptual_transform == True)
                         & (df.use_ssim_specified == True) & (df.use_ssim == True)
                         & (df.use_grad_weight == False),
        "J": base_logexp & (df.color_space == "raw") & (df.use_perceptual_transform == True)
                         & (df.use_ssim == True) & (df.use_grad_weight == True)
                         & (df.grad_weight_type == "max_grad_weight"),
        # R: no perceptual transform, SSIM explicitly on, max grad weighting
        # (raw_l1reinhard_logexp_maxgradweight_ssimTrue.yaml).
        "R": base_logexp & (df.color_space == "raw") & (df.use_perceptual_transform == False)
                         & (df.use_ssim_specified == True) & (df.use_ssim == True)
                         & (df.use_grad_weight == True) & (df.grad_weight_type == "max_grad_weight"),
        # S: no perceptual transform, SSIM explicitly on, no grad weighting.
        "S": base_logexp & (df.color_space == "raw") & (df.use_perceptual_transform == False)
                         & (df.use_ssim_specified == True) & (df.use_ssim == True)
                         & (df.use_grad_weight == False),
        # K/L: plain l1 loss (no reinhard tonemapping), srgb color space --
        # without vs. with logexp.
        "K": plain_l1 & (df.color_space == "srgb") & (df.use_logexp == False)
                      & (df.use_ssim_specified == False) & (df.use_grad_weight == False),
        "L": plain_l1 & (df.color_space == "srgb") & (df.use_logexp == True)
                      & (df.use_ssim_specified == False) & (df.use_grad_weight == False),
        # M: l1_reinhard WITHOUT logexp (baseline).
        "M": base_nologexp & (df.color_space == "srgb") & (df.use_ssim_specified == False)
                           & (df.use_grad_weight == False),
        # N: use_ssim key is absent from config.yml entirely (not explicitly set either way).
        "N": base_logexp & (df.color_space == "srgb") & (df.use_ssim_specified == False)
                         & (df.use_grad_weight == False),
        # O: use_ssim absent AND grad_weight_type == max_grad_weight (l1reinhard_logexp_maxgradweight.yaml).
        "O": base_logexp & (df.color_space == "srgb") & (df.use_ssim_specified == False)
                         & (df.use_grad_weight == True) & (df.grad_weight_type == "max_grad_weight"),
        # P/Q: use_ssim explicitly set to false in config.yml (the "_ssimFalse" runs)
        "P": base_logexp & (df.color_space == "srgb") & (df.use_ssim_specified == True) & (df.use_ssim == False)
                         & (df.use_grad_weight == False),
        "Q": base_logexp & (df.color_space == "srgb") & (df.use_ssim_specified == True) & (df.use_ssim == False)
                         & (df.use_grad_weight == True) & (df.grad_weight_type == "max_grad_weight"),
    }


def compute_results(df, scenes):
    masks = build_masks(df)
    results = {}
    for key, mask in masks.items():
        sub = df[mask]
        row = {}
        for scene in scenes:
            s = sub[sub.scene == scene]
            ate = s["ate_rmse"].dropna()
            psnr = s["psnr"].dropna()
            ssim = s["ssim"].dropna()
            lpips = s["lpips"].dropna()
            # psnr_mu (mu-law PSNR on the linear HDR image) is only ever computed for
            # raw/HDR runs (utils/eval_utils.py only fills it in when raw=True), so this
            # is empty/NaN for every LDR (srgb) config -- those cells render as "-".
            psnr_mu = s["psnr_mu"].dropna()
            # depth_l1 (meters, converted to cm at table-generation time like ate_rmse)
            # is color-space-agnostic, unlike psnr_mu -- see run_al_posteval.py's
            # --include-ldr flag for how LDR/srgb rows get it backfilled.
            depth_l1 = s["depth_l1"].dropna()
            row[scene] = {
                "ate_mean": ate.mean() if len(ate) else None,
                "ate_std": ate.std() if len(ate) > 1 else None,
                "psnr_mean": psnr.mean() if len(psnr) else None,
                "psnr_std": psnr.std() if len(psnr) > 1 else None,
                "ssim_mean": ssim.mean() if len(ssim) else None,
                "ssim_std": ssim.std() if len(ssim) > 1 else None,
                "lpips_mean": lpips.mean() if len(lpips) else None,
                "lpips_std": lpips.std() if len(lpips) > 1 else None,
                "psnr_mu_mean": psnr_mu.mean() if len(psnr_mu) else None,
                "psnr_mu_std": psnr_mu.std() if len(psnr_mu) > 1 else None,
                "depth_l1_mean": depth_l1.mean() if len(depth_l1) else None,
                "depth_l1_std": depth_l1.std() if len(depth_l1) > 1 else None,
                "n": len(s),
            }
        results[key] = row
    return results


def best_per_scene(results, scenes, field, pick_min):
    best = {}
    for scene in scenes:
        vals = [(k, results[k][scene][field]) for k in results if results[k][scene][field] is not None]
        if not vals:
            best[scene] = None
            continue
        best[scene] = (min if pick_min else max)(vals, key=lambda x: x[1])[0]
    return best


def fmt_cell(mean, std, n, decimals):
    if n == 0 or mean is None:
        return '<span class="na">-</span>'
    m = f"{mean:.{decimals}f}"
    if std is None or n == 1:
        return f'<span class="val">{m}</span><span class="n">n=1</span>'
    s = f"{std:.{decimals}f}"
    return f'<span class="val">{m}</span><span class="pm">+/-{s}</span><span class="n">n={n}</span>'


def config_cell_html(key):
    cs, loss, use_logexp, perc, ssim, gw = CONFIG_DESC[key]
    if use_logexp == "mlp":
        logexp_label = "color mlp"
    else:
        logexp_label = "logexp +" if use_logexp else "logexp -"
    tags = f'<span class="tag cs-{cs}">{cs}</span>'
    tags += f'<span class="tag">{loss}</span>'
    tags += f'<span class="tag">{logexp_label}</span>'
    if perc:
        tags += f'<span class="tag">{perc}</span>'
    tags += f'<span class="tag">{ssim}</span><span class="tag">{gw}</span>'
    return f'<td class="cfgcol"><span class="key">{key}</span>{tags}</td>'


def build_metric_table(results, scenes, scene_labels, metric, decimals, best_map):
    thead = '<tr><th class="cfgcol">config</th>' + "".join(
        f"<th>{scene_labels[s]}</th>" for s in scenes
    ) + "</tr>"
    rows = []
    for key in CONFIG_DESC:
        cells = []
        for scene in scenes:
            d = results[key][scene]
            cell_html = fmt_cell(d[f"{metric}_mean"], d[f"{metric}_std"], d["n"], decimals)
            cls = "best" if best_map[scene] == key else ""
            cells.append(f'<td class="{cls}">{cell_html}</td>')
        rows.append(f"<tr>{config_cell_html(key)}{''.join(cells)}</tr>")
    return f"<table>\n<thead>{thead}</thead>\n<tbody>{''.join(rows)}</tbody>\n</table>"


def build_count_table(results, scenes, scene_labels):
    thead = '<tr><th class="cfgcol">config</th>' + "".join(
        f"<th>{scene_labels[s]}</th>" for s in scenes
    ) + '<th class="totalcol">total</th></tr>'
    rows = []
    col_totals = {s: 0 for s in scenes}
    for key in CONFIG_DESC:
        cells = []
        row_total = 0
        for scene in scenes:
            n = results[key][scene]["n"]
            row_total += n
            col_totals[scene] += n
            cls = "zero" if n == 0 else ""
            cells.append(f'<td class="{cls}">{n if n else "-"}</td>')
        rows.append(f"<tr>{config_cell_html(key)}{''.join(cells)}<td class=\"totalcol\">{row_total}</td></tr>")
    total_row = (
        '<tr class="totalrow"><td class="cfgcol">total</td>'
        + "".join(f"<td>{col_totals[s]}</td>" for s in scenes)
        + f'<td class="totalcol">{sum(col_totals.values())}</td></tr>'
    )
    return f"<table>\n<thead>{thead}</thead>\n<tbody>{''.join(rows)}{total_row}</tbody>\n</table>"


def save_flat_csv(results, scenes, path, fields, add_summary=False):
    single_field = fields[0] if len(fields) == 1 else None
    rows = []
    for key in CONFIG_DESC:
        cs, loss, use_logexp, perc, ssim, gw = CONFIG_DESC[key]
        row = {"config": key, "color_space": cs, "loss": loss, "use_logexp": use_logexp,
               "perc": perc, "ssim": ssim, "grad_weight": gw}
        scene_vals = []
        for scene in scenes:
            d = results[key][scene]
            if single_field is not None:
                val = d[single_field]
                row[scene] = val
                if val is not None:
                    scene_vals.append(val)
            else:
                for field in fields:
                    row[f"{scene}_{field}"] = d[field]
        if add_summary:
            vals = pd.Series(scene_vals, dtype=float)
            row["mean"] = vals.mean() if len(vals) else None
            row["std_dev"] = vals.std() if len(vals) > 1 else None
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


# Ablation rows: (l1_reinhard?, log-reparam?, LDR config key, HDR config key).
# LDR = srgb, HDR = raw. Each key is the "base" member of its family (no
# perceptual transform, no SSIM term, no grad weighting) so the only things
# that vary row-to-row are the L1-Reinhard and log-reparameterization toggles.
ABLATION_ROWS = [
    (False, False, "K", "A"),
    (False, True,  "L", "B"),
    (True,  False, "M", "C"),
    (True,  True,  "N", "D"),
]

# Sub-ablation rows for the fixed "log. param. + L1-Reinhard" setting,
# varying L_SSIM (whether the SSIM term is active) and grad-weight (max).
# (l_ssim_label, weight_label, LDR config key, HDR config key)
SSIM_WEIGHT_ROWS = [
    ("NO",  "NO", "P", "D"),   # ssim off, grad-weight off
    ("NO",  "YES", "Q", "F"),   # ssim off, grad-weight on
    ("YES", "NO",  "N", "I"),   # ssim on,  grad-weight off
    ("YES", "YES", "O", "R"),   # ssim on,  grad-weight on
]


def scene_mean_of_means(results, scenes, key, field):
    vals = [results[key][scene][field] for scene in scenes if results[key][scene][field] is not None]
    return sum(vals) / len(vals) if vals else None


def compute_ablation_stats(results, scenes):
    stats = {}
    all_row_sets = [ABLATION_ROWS, SSIM_WEIGHT_ROWS]
    for row_set in all_row_sets:
        for *_, ldr_key, hdr_key in row_set:
            for key in (ldr_key, hdr_key):
                if key in stats:
                    continue
                ate_m = scene_mean_of_means(results, scenes, key, "ate_mean")
                depth_l1_m = scene_mean_of_means(results, scenes, key, "depth_l1_mean")
                stats[key] = {
                    "ate_cm": ate_m * 100 if ate_m is not None else None,
                    "psnr": scene_mean_of_means(results, scenes, key, "psnr_mean"),
                    "ssim": scene_mean_of_means(results, scenes, key, "ssim_mean"),
                    "lpips": scene_mean_of_means(results, scenes, key, "lpips_mean"),
                    # None for every LDR key -- psnr_mu only exists for HDR/raw configs.
                    "psnr_mu": scene_mean_of_means(results, scenes, key, "psnr_mu_mean"),
                    # None until backfilled -- see run_al_posteval.py's --include-ldr flag.
                    "depth_l1_cm": depth_l1_m * 100 if depth_l1_m is not None else None,
                }
    return stats


def save_ablation_csv(stats, path):
    # hdr_psnr_mu only (no ldr_psnr_mu column): psnr_mu is a linear-HDR-domain metric,
    # it has no LDR/srgb counterpart, not just a "not yet computed" gap.
    cols = ["l1_reinhard", "log_reparam", "ldr_config", "ldr_ate_rmse_cm",
            "ldr_psnr", "ldr_ssim", "ldr_lpips",
            "hdr_config", "hdr_ate_rmse_cm", "hdr_psnr", "hdr_ssim", "hdr_lpips", "hdr_psnr_mu"]
    rows = []
    for reinhard, logexp, ldr_key, hdr_key in ABLATION_ROWS:
        row = {"l1_reinhard": r"\cmark" if reinhard else r"\xmark", "log_reparam": r"\cmark" if logexp else r"\xmark"}
        for group, key in (("ldr", ldr_key), ("hdr", hdr_key)):
            s = stats[key]
            row[f"{group}_config"] = key
            row[f"{group}_ate_rmse_cm"] = s["ate_cm"]
            row[f"{group}_psnr"] = s["psnr"]
            row[f"{group}_ssim"] = s["ssim"]
            row[f"{group}_lpips"] = s["lpips"]
        row["hdr_psnr_mu"] = stats[hdr_key]["psnr_mu"]
        rows.append(row)

    # Blank separator then sub-ablation section
    rows.append({c: "" for c in cols})
    rows.append({"l1_reinhard": "L_SSIM", "log_reparam": "Weight",
                 "ldr_config": "log. param. + L1-Reinhard (LDR)", "ldr_ate_rmse_cm": "",
                 "ldr_psnr": "", "ldr_ssim": "", "ldr_lpips": "",
                 "hdr_config": "log. param. + L1-Reinhard (HDR)", "hdr_ate_rmse_cm": "",
                 "hdr_psnr": "", "hdr_ssim": "", "hdr_lpips": "", "hdr_psnr_mu": ""})
    for ssim_label, weight_label, ldr_key, hdr_key in SSIM_WEIGHT_ROWS:
        row = {"l1_reinhard": ssim_label, "log_reparam": weight_label}
        for group, key in (("ldr", ldr_key), ("hdr", hdr_key)):
            s = stats[key]
            row[f"{group}_config"] = key
            row[f"{group}_ate_rmse_cm"] = s["ate_cm"]
            row[f"{group}_psnr"] = s["psnr"]
            row[f"{group}_ssim"] = s["ssim"]
            row[f"{group}_lpips"] = s["lpips"]
        row["hdr_psnr_mu"] = stats[hdr_key]["psnr_mu"]
        rows.append(row)

    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def _fmt_num(val, decimals):
    return f"{val:.{decimals}f}" if val is not None else "---"


# Top-3 highlight colors for the ablation LaTeX table, best to 3rd-best, per side.
RANK_COLORS = {
    "ldr": ("FF9999", "FCDFD8", "fffbda"),
    "hdr": ("99E4B0", "d8fcdb", "fffbda"),
}

# field -> whether a lower value is better (True) or higher is better (False).
FIELD_LOWER_IS_BETTER = {
    "ate_cm": True, "psnr": False, "ssim": False, "lpips": True, "psnr_mu": False,
    "depth_l1_cm": True,
}


def _rank_color_maps(stats, rows):
    """value -> hex color for the top-3 (best/2nd/3rd) distinct values in each
    (side, field) column, pooled across all rows (both ablation blocks)."""
    color_maps = {}
    for side, key_idx in (("ldr", 2), ("hdr", 3)):
        colors = RANK_COLORS[side]
        for field, lower_is_better in FIELD_LOWER_IS_BETTER.items():
            vals = [stats[row[key_idx]][field] for row in rows if stats[row[key_idx]][field] is not None]
            distinct = sorted(set(vals), reverse=not lower_is_better)
            color_maps[(side, field)] = {v: colors[i] for i, v in enumerate(distinct[:3])}
    return color_maps


def _fmt_num_colored(val, decimals, color):
    if val is None:
        return "---"
    text = f"{val:.{decimals}f}"
    return rf"\cellcolor[HTML]{{{color}}}{text}" if color else text


def _centered_symbol(text):
    """Force a symbol into a fixed-width, horizontally centered box. A "c"
    column only centers each cell's own (natural-width) bounding box, so a
    narrow "\\xmark" and a much wider "\\cmark" end up centered on different
    axes and look misaligned column-to-column; a shared makebox width fixes
    that by centering every symbol in the same box."""
    return r"\makebox[1.2em][c]{%s}" % text


def _toggle_cell(is_on):
    return _centered_symbol(r"\textbf{\cmark}" if is_on else r"\xmark")


def _metric_cells(s, side, color_maps):
    cells = [
        _fmt_num_colored(s["ate_cm"], 2, color_maps[(side, "ate_cm")].get(s["ate_cm"])),
        _fmt_num_colored(s["psnr"], 2, color_maps[(side, "psnr")].get(s["psnr"])),
        _fmt_num_colored(s["ssim"], 3, color_maps[(side, "ssim")].get(s["ssim"])),
        _fmt_num_colored(s["lpips"], 3, color_maps[(side, "lpips")].get(s["lpips"])),
    ]
    if side == "hdr":
        # PSNR-mu only exists in the linear-HDR domain -- no LDR/srgb counterpart,
        # so it's appended here (rightmost) for the HDR block only.
        cells.append(_fmt_num_colored(s["psnr_mu"], 2, color_maps[(side, "psnr_mu")].get(s["psnr_mu"])))
    return cells


def ablation_latex(stats):
    color_maps = _rank_color_maps(stats, ABLATION_ROWS + SSIM_WEIGHT_ROWS)
    # In the base ablation block (ABLATION_ROWS) grad-weight is never on, and
    # whether SSIM is active differs by side rather than by row: LDR base
    # configs (K/L/M/N) leave use_ssim unset (defaults to on), HDR base
    # configs (A/B/C/D) run without it -- so it's noted once, not per-row.
    ssim_note = _centered_symbol("*")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{ccccccccccccc}",
        r"\toprule",
        r"\multicolumn{4}{c}{\textbf{Config}} & \multicolumn{4}{c}{\textbf{LDR}} & \multicolumn{5}{c}{\textbf{HDR}} \\",
        r"\cmidrule(lr){1-4} \cmidrule(lr){5-8} \cmidrule(lr){9-13}",
        r"+ Weight & + $L_{\text{SSIM}}$ & + L1-Reinhard & + log reparam. & ATE RMSE (cm)$\downarrow$ & PSNR (dB)$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ & ATE RMSE (cm)$\downarrow$ & PSNR (dB)$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ & PSNR-$\mu$ (dB)$\uparrow$ \\ \midrule",
    ]
    n_ablation_rows = len(ABLATION_ROWS)
    for i, (reinhard, logexp, ldr_key, hdr_key) in enumerate(ABLATION_ROWS):
        reinhard_cell = _toggle_cell(reinhard)
        logexp_cell = _toggle_cell(logexp)
        ldr, hdr = stats[ldr_key], stats[hdr_key]
        cells = [_toggle_cell(False), ssim_note, reinhard_cell, logexp_cell]
        for side, s in (("ldr", ldr), ("hdr", hdr)):
            cells += _metric_cells(s, side, color_maps)
        line = " & ".join(cells) + r" \\"
        if i == n_ablation_rows - 1:
            line += r" \cdashline{1-13}"
        lines.append(line)
    for ssim_label, weight_label, ldr_key, hdr_key in SSIM_WEIGHT_ROWS:
        ssim_cell = _toggle_cell(ssim_label == "YES")
        weight_cell = _toggle_cell(weight_label == "YES")
        ldr, hdr = stats[ldr_key], stats[hdr_key]
        # L1-Reinhard and log reparam. are fixed on for this sub-ablation.
        cells = [weight_cell, ssim_cell, _toggle_cell(True), _toggle_cell(True)]
        for side, s in (("ldr", ldr), ("hdr", hdr)):
            cells += _metric_cells(s, side, color_maps)
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Ablation study of different configuration components on LDR and HDR outputs across 3 runs and across all the scenes. The asterisk * marks that the baseline version of LDR includes a $L_{\text{SSIM}}$ term, while the vanilla HDR version does not include it.}",
        r"\label{tab:ablation}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def _per_scene_rank_color_map(results, scenes, rows, side, key_idx):
    """(scene or "mean") -> {ate value -> hex color} for the top-3 (lowest,
    i.e. best) distinct values across all combo rows on one side (hdr/ldr).
    The "mean" column ranks each row's across-scene mean ATE (same value as
    the per-scene "Mean" column of the table)."""
    colors = RANK_COLORS[side]
    maps = {}
    for scene in scenes:
        vals = [
            results[row[key_idx]][scene]["ate_mean"]
            for row in rows
            if results[row[key_idx]][scene]["ate_mean"] is not None
        ]
        distinct = sorted(set(vals))
        maps[scene] = {v: colors[i] for i, v in enumerate(distinct[:3])}
    mean_vals = [
        m for m in (scene_mean_of_means(results, scenes, row[key_idx], "ate_mean") for row in rows)
        if m is not None
    ]
    distinct_means = sorted(set(mean_vals))
    maps["mean"] = {v: colors[i] for i, v in enumerate(distinct_means[:3])}
    return maps


def ablation_latex_per_scene(results, scenes, scene_labels):
    rows = ABLATION_ROWS + SSIM_WEIGHT_ROWS
    n_ablation_rows = len(ABLATION_ROWS)
    n_rows = len(rows)
    n_scenes = len(scenes)
    total_cols = 6 + n_scenes  # Image + 4 config cols + one per scene + Mean

    hdr_color_map = _per_scene_rank_color_map(results, scenes, rows, "hdr", 3)
    ldr_color_map = _per_scene_rank_color_map(results, scenes, rows, "ldr", 2)

    def config_cells(row_idx, row, side):
        # Same per-row config semantics as ablation_latex(): the first
        # n_ablation_rows rows come from ABLATION_ROWS (Weight off, L1-Reinhard/
        # log-reparam vary; L_SSIM isn't toggled row-to-row here but differs by
        # side -- LDR base configs (K/L/M/N) leave use_ssim unset, which defaults
        # to on, while HDR base configs (A/B/C/D) run without it); the rest come
        # from SSIM_WEIGHT_ROWS (L1-Reinhard/log-reparam fixed on, Weight/L_SSIM
        # vary, same for both sides).
        if row_idx < n_ablation_rows:
            reinhard, logexp, _, _ = row
            weight = _toggle_cell(False)
            ssim = _toggle_cell(side == "ldr")
            reinhard_cell = _toggle_cell(reinhard)
            logexp_cell = _toggle_cell(logexp)
        else:
            ssim_label, weight_label, _, _ = row
            weight = _toggle_cell(weight_label == "YES")
            ssim = _toggle_cell(ssim_label == "YES")
            reinhard_cell = _toggle_cell(True)
            logexp_cell = _toggle_cell(True)
        return [weight, ssim, reinhard_cell, logexp_cell]

    def scene_and_mean_cells(key, color_map):
        # color_map keys are the raw ate_mean values (meters); look up the
        # color with that value before converting to cm for display.
        cells = []
        for scene in scenes:
            val = results[key][scene]["ate_mean"]
            color = color_map[scene].get(val) if val is not None else None
            val_cm = val * 100 if val is not None else None
            cells.append(_fmt_num_colored(val_cm, 2, color))
        mean_val = scene_mean_of_means(results, scenes, key, "ate_mean")
        mean_color = color_map["mean"].get(mean_val) if mean_val is not None else None
        mean_val_cm = mean_val * 100 if mean_val is not None else None
        cells.append(_fmt_num_colored(mean_val_cm, 2, mean_color))
        return cells

    def side_block(side_label, side, key_idx, color_map):
        block = []
        for i, row in enumerate(rows):
            key = row[key_idx]
            label = r"\multirow{%d}{*}{%s}" % (n_rows, side_label) if i == 0 else ""
            cells = [label] + config_cells(i, row, side) + scene_and_mean_cells(key, color_map)
            line = " & ".join(cells) + r" \\"
            if i == n_ablation_rows - 1:
                line += r" \cdashline{2-%d}" % total_cols
            elif i == n_rows - 1:
                line += r" \hline"
            block.append(line)
        return block

    scene_header = " & ".join(scene_labels[s] for s in scenes) + r" & \textbf{Mean}"
    lines = [
        r"% Requires \usepackage{multirow} (for \multirow), \usepackage[table]{xcolor}"
        r" (for \cellcolor[HTML]) and \usepackage{arydshln} (for \cdashline) in the preamble.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{%s}" % ("c" * total_cols),
        r"\hline",
        (r"\multirow{2}{*}{\mathbf{Image}} & \multicolumn{4}{c}{\mathbf{Config}} & \multicolumn{%d}{c}{\mathbf{ATE RMSE} (cm)$\downarrow$} \\ \cline{2-%d}"
         % (n_scenes + 1, total_cols)),
        (r" & + Weight & + $L_{\text{SSIM}}$ & + L1-Reinhard & + log reparam. & "
         + scene_header + r" \\ \hline"),
    ]
    lines += side_block("HDR", "hdr", 3, hdr_color_map)
    lines += side_block("LDR", "ldr", 2, ldr_color_map)
    lines += [
        r"\end{tabular}%",
        r"}",
        r"\caption{Ablation study of different configuration components on LDR and HDR outputs per scene across 3 runs.}",
        r"\label{tab:ablation_per_scene}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


# Row label -> CONFIG_DESC key. MonoGS is K: srgb, plain l1 (no L1-Reinhard),
# no log-reparam, no grad-weight, and use_ssim unset -- which for srgb defaults
# to on, so it's not called out explicitly. Vanilla HDR is A: the raw mirror
# of K (plain l1, no log-reparam, no grad-weight), where an unset use_ssim
# defaults to *off* -- the opposite default from srgb -- so A has no SSIM
# term. O and R are our best LDR and HDR configs -- both are the all-toggles-on
# row of their respective ablation block (L1-Reinhard + log reparam + SSIM +
# max grad weight).
RESULTS_TABLE_CONFIG_KEYS = {
    "MonoGS": "K",
    "Ours (LDR)": "O",
    "Vanilla HDR": "A",
    "Ours (HDR)": "R",
}
RESULTS_TABLE_LDR_ROWS = ["MonoGS", "SplaTAM", "Gaussian SLAM", "Ours (LDR)"]
RESULTS_TABLE_HDR_ROWS = ["Vanilla HDR", "Ours (HDR)"]
# Published numbers for other methods (not in results.csv) -- never highlighted.
RESULTS_TABLE_EXTERNAL_STATS = {
    "SplaTAM": {"ate_cm": 89.29, "psnr": 19.1540, "ssim": 0.7077, "lpips": 0.404, "depth_l1_cm": 91.42},
    "Gaussian SLAM": {"ate_cm": 86.93, "psnr": 21.86, "ssim": 0.803, "lpips": 0.384, "depth_l1_cm": 55.46},
}
# \cite{} key for rows naming another method's published numbers -- not applied to
# our own rows (Ours (LDR)/Vanilla HDR/Ours (HDR)).
RESULTS_TABLE_CITE_KEYS = {
    "MonoGS": "monogs",
    "SplaTAM": "splatam",
    "Gaussian SLAM": "gaussianslam",
}


def _small_rank_color_map(stats_by_row, colorable_rows, colors):
    maps = {}
    for field, lower_is_better in FIELD_LOWER_IS_BETTER.items():
        vals = [stats_by_row[r][field] for r in colorable_rows if stats_by_row[r][field] is not None]
        distinct = sorted(set(vals), reverse=not lower_is_better)
        maps[field] = {v: colors[i] for i, v in enumerate(distinct[:3])}
    return maps


def results_table_latex(ablation_stats):
    stats_by_row = dict(RESULTS_TABLE_EXTERNAL_STATS)
    for row, key in RESULTS_TABLE_CONFIG_KEYS.items():
        stats_by_row[row] = ablation_stats[key]

    ldr_color_map = _small_rank_color_map(stats_by_row, ["MonoGS", "Ours (LDR)"], RANK_COLORS["ldr"])
    hdr_color_map = _small_rank_color_map(stats_by_row, ["Vanilla HDR", "Ours (HDR)"], RANK_COLORS["hdr"])
    no_color_rows = {"SplaTAM", "Gaussian SLAM"}

    def row_cells(row):
        s = stats_by_row[row]
        if row in no_color_rows:
            color_map = {}
        elif row in RESULTS_TABLE_LDR_ROWS:
            color_map = ldr_color_map
        else:
            color_map = hdr_color_map
        # mu-PSNR (mu-law, linear-HDR-domain metric) has no LDR/srgb counterpart --
        # only the raw/HDR rows (Vanilla HDR, Ours (HDR)) get a value, LDR rows
        # (including the external SplaTAM/Gaussian SLAM rows) always show "-".
        if row in RESULTS_TABLE_HDR_ROWS:
            psnr_mu_cell = _fmt_num_colored(s["psnr_mu"], 2, color_map.get("psnr_mu", {}).get(s["psnr_mu"]))
        else:
            psnr_mu_cell = "-"
        # Depth L1 (cm) applies to both LDR and HDR rows -- unlike psnr_mu, it's not
        # restricted to the HDR side. It reads "-" only where the value hasn't been
        # backfilled yet (run_al_posteval.py --include-ldr) or, for the external
        # SplaTAM/Gaussian SLAM rows, where no published number exists at all.
        depth_val = s.get("depth_l1_cm")
        depth_cell = (
            _fmt_num_colored(depth_val, 2, color_map.get("depth_l1_cm", {}).get(depth_val))
            if depth_val is not None else "-"
        )
        return [
            _fmt_num_colored(s["ate_cm"], 2, color_map.get("ate_cm", {}).get(s["ate_cm"])),
            psnr_mu_cell,
            _fmt_num_colored(s["psnr"], 2, color_map.get("psnr", {}).get(s["psnr"])),
            _fmt_num_colored(s["ssim"], 3, color_map.get("ssim", {}).get(s["ssim"])),
            _fmt_num_colored(s["lpips"], 3, color_map.get("lpips", {}).get(s["lpips"])),
            depth_cell,
        ]

    def row_label(row):
        cite_key = RESULTS_TABLE_CITE_KEYS.get(row)
        return rf"{row} \cite{{{cite_key}}}" if cite_key else row

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\footnotesize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \begin{tabular}{@{}c@{}} \textbf{ATE} \\ (cm) $\downarrow$\end{tabular} ",
        r" & \begin{tabular}{@{}c@{}}\textbf{PSNR-$\mu$} \\ (dB) $\uparrow$\end{tabular} ",
        r" & \begin{tabular}{@{}c@{}}\textbf{PSNR} \\ (dB) $\uparrow$\end{tabular} ",
        r" & \begin{tabular}{@{}c@{}}\textbf{SSIM} \\ $\uparrow$\end{tabular} ",
        r" & \begin{tabular}{@{}c@{}}\textbf{LPIPS} \\ $\downarrow$\end{tabular} ",
        r" & \begin{tabular}{@{}c@{}}\textbf{Depth $L_1$} \\ (cm) $\downarrow$\end{tabular} \\ \midrule",
    ]
    for row in RESULTS_TABLE_LDR_ROWS:
        lines.append(row_label(row) + " & " + " & ".join(row_cells(row)) + r" \\")
    lines.append(r"\cmidrule(l){1-7}")
    for row in RESULTS_TABLE_HDR_ROWS:
        lines.append(row_label(row) + " & " + " & ".join(row_cells(row)) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{Quantitative results across scenes. Besides $\mu$-PSNR, all "
        r"rendering metrics are computed over the tonemapped version of the HDR "
        r"renders. Note that Vanilla HDR stands for the raw adaptation of HDR to "
        r"MonoGS without any of our further changes.}",
        r"\label{tab:results}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# ATE RMSE (cm) per scene for external baseline methods that only report ATE (no
# rendering metrics, so they don't fit results_table_latex's per-method row).
# "FAIL" marks a scene where the published run failed to track / diverged.
RESULTS_ATE_PER_SCENE_EXTERNAL = {
    "SplaTAM": {
        "cabin": 48.76, "bottles": 85.42, "boxes": 163.02, "christmas": 57.89,
        "coffee": "FAIL", "nerdy_robot": 25.84, "small_city": "FAIL",
        "candles": "FAIL", "kitchen": 23.24, "coat_rack": 220.88,
    },
    "Gaussian SLAM": {
        "cabin": 96.04, "bottles": 13.88, "boxes": 79.98, "christmas": 177.55,
        "coffee": 126.19, "nerdy_robot": 39.90, "small_city": 141.96,
        "candles": "FAIL", "kitchen": 31.74, "coat_rack": 75.13,
    },
    "Droid-W": {
        "cabin": 7.34, "bottles": 10.46, "boxes": 9.16, "christmas": 7.72,
        "coffee": "FAIL", "nerdy_robot": 8.17, "small_city": 18.27,
        "candles": 7.37, "kitchen": 6.77, "coat_rack": 71.42,
    },
    "ORB-SLAM 2": {
        "cabin": 0.89, "bottles": 3.51, "boxes": 2.05, "christmas": 1.57,
        "coffee": 18.01, "nerdy_robot": 4.38, "small_city": 1.07,
        "candles": 0.75, "kitchen": 0.42, "coat_rack": 7.37,
    },
}

# Shared column order for both per-scene tables (ATE and rendering metrics).
RESULTS_PER_SCENE_ORDER = [
    "bottles", "boxes", "cabin", "candles", "christmas",
    "coat_rack", "coffee", "kitchen", "nerdy_robot", "small_city",
]

# Droid-W/ORB-SLAM 2 (ATE-only, no LDR/HDR distinction) lead the table, followed by
# the results_table_latex baseline/Ours (LDR) row set; HDR rows stay a separate
# group below the rule.
RESULTS_ATE_PER_SCENE_ROWS = ["Droid-W", "ORB-SLAM 2", "MonoGS", "SplaTAM", "Gaussian SLAM", "Ours (LDR)"]
RESULTS_ATE_PER_SCENE_HDR_ROWS = ["Vanilla HDR", "Ours (HDR)"]
# Droid-W/ORB-SLAM 2 sit outside the LDR/HDR method comparison this table is
# highlighting -- excluded from both the best-3 ranking pool and from ever being
# colored themselves, even when a value happens to match a highlighted one.
RESULTS_ATE_PER_SCENE_UNRANKED_ROWS = ["Droid-W", "ORB-SLAM 2"]


def ate_per_scene_table_latex(results, scene_order, scene_labels, caption, label):
    """ATE RMSE (cm) per scene, averaged across runs only (not across scenes, unlike
    results_table_latex/across_models_table_latex) -- one column per scene. Best
    (lowest) values per scene column are highlighted, ranked jointly across LDR and
    HDR rows (not split by side like the other per-scene/ablation tables), using only
    the HDR green shades from RANK_COLORS. Droid-W/ORB-SLAM 2 are excluded from that
    ranking (see RESULTS_ATE_PER_SCENE_UNRANKED_ROWS)."""
    rankable_rows = [
        r for r in RESULTS_ATE_PER_SCENE_ROWS if r not in RESULTS_ATE_PER_SCENE_UNRANKED_ROWS
    ] + RESULTS_ATE_PER_SCENE_HDR_ROWS

    def raw_value(row, scene):
        if row in RESULTS_ATE_PER_SCENE_EXTERNAL:
            return RESULTS_ATE_PER_SCENE_EXTERNAL[row].get(scene)
        key = RESULTS_TABLE_CONFIG_KEYS[row]
        ate = results[key][scene]["ate_mean"]
        return ate * 100 if ate is not None else None

    def avg_value(row):
        vals = [v for v in (raw_value(row, scene) for scene in scene_order) if isinstance(v, (int, float))]
        return sum(vals) / len(vals) if vals else None

    colors = RANK_COLORS["hdr"]
    color_maps = {}
    for scene in scene_order:
        vals = [raw_value(row, scene) for row in rankable_rows]
        numeric_vals = [v for v in vals if isinstance(v, (int, float))]
        distinct = sorted(set(numeric_vals))  # ascending: lower ATE is better
        color_maps[scene] = {v: colors[i] for i, v in enumerate(distinct[:3])}
    avg_vals = [avg_value(row) for row in rankable_rows]
    avg_numeric = [v for v in avg_vals if v is not None]
    avg_distinct = sorted(set(avg_numeric))
    avg_color_map = {v: colors[i] for i, v in enumerate(avg_distinct[:3])}

    def fmt_cell(row, scene):
        val = raw_value(row, scene)
        if val is None:
            return "-"
        if isinstance(val, str):
            return rf"\red{{{val}}}"
        color = color_maps[scene].get(val) if row not in RESULTS_ATE_PER_SCENE_UNRANKED_ROWS else None
        text = f"{val:.2f}"
        return rf"\cellcolor[HTML]{{{color}}}{text}" if color else text

    def fmt_avg_cell(row):
        val = avg_value(row)
        if val is None:
            return "-"
        color = avg_color_map.get(val) if row not in RESULTS_ATE_PER_SCENE_UNRANKED_ROWS else None
        text = f"{val:.2f}"
        return rf"\cellcolor[HTML]{{{color}}}{text}" if color else text

    def row_values(row):
        return [fmt_cell(row, scene) for scene in scene_order] + [fmt_avg_cell(row)]

    def row_label(row):
        cite_key = RESULTS_TABLE_CITE_KEYS.get(row)
        return rf"{row} \cite{{{cite_key}}}" if cite_key else row

    header = " & ".join(scene_labels[s] for s in scene_order) + r" & \textbf{Mean}"
    n_cols = len(scene_order) + 2
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l%s}" % ("c" * (len(scene_order) + 1)),
        r"\toprule",
        r"Method & " + header + r" \\ \midrule",
    ]
    for row in RESULTS_ATE_PER_SCENE_UNRANKED_ROWS:
        lines.append(row_label(row) + " & " + " & ".join(row_values(row)) + r" \\")
    lines.append(r"\cdashline{1-%d}" % n_cols)
    rows_after_cdash = [r for r in RESULTS_ATE_PER_SCENE_ROWS if r not in RESULTS_ATE_PER_SCENE_UNRANKED_ROWS]
    for i, row in enumerate(rows_after_cdash):
        prefix = r"\rule{0pt}{2.2ex} " if i == 0 else ""
        lines.append(prefix + row_label(row) + " & " + " & ".join(row_values(row)) + r" \\")
    lines.append(r"\cmidrule(l){1-%d}" % n_cols)
    for row in RESULTS_ATE_PER_SCENE_HDR_ROWS:
        lines.append(row_label(row) + " & " + " & ".join(row_values(row)) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


# Rendering-metric rows for table_results_rend_across_models_per_scene.txt. Same
# own-config methods as results_table_latex (RESULTS_TABLE_CONFIG_KEYS) plus
# SplaTAM/Gaussian SLAM/Droid-W (external methods with a published per-scene
# rendering breakdown, see RESULTS_REND_PER_SCENE_EXTERNAL below) -- ORB-SLAM 2
# has none, so it's left out here. Droid-W leads the LDR row order; MonoGS sits
# directly above Ours (LDR).
RESULTS_REND_PER_SCENE_LDR_METHODS = ["Droid-W", "SplaTAM", "Gaussian SLAM", "MonoGS", "Ours (LDR)"]
# HDR mirrors of Droid-W/SplaTAM/Gaussian SLAM (see the "_HDR" entries in
# RESULTS_REND_PER_SCENE_EXTERNAL) lead the HDR block, same order as the LDR
# side, followed by Vanilla HDR/Ours (HDR).
RESULTS_REND_PER_SCENE_HDR_METHODS = ["Droid-W_HDR", "SplaTAM_HDR", "Gaussian SLAM_HDR", "Vanilla HDR", "Ours (HDR)"]
# Excluded from the best-3 ranking/coloring (and never colored itself) -- an external
# feature-based tracking reference rather than a direct photometric 3DGS baseline,
# same rationale as RESULTS_ATE_PER_SCENE_UNRANKED_ROWS.
RESULTS_REND_PER_SCENE_UNRANKED_METHODS = ["Droid-W", "Droid-W_HDR"]
# (field key into compute_results' per-scene dict, decimals, Metric-column label).
# depth_l1_mean is in meters (like compute_results' per-scene dict) and gets the
# same *100 -> cm conversion as ate_mean, applied in raw_value below.
RESULTS_REND_PER_SCENE_METRICS = [
    ("psnr_mean", 2, r"PSNR $\uparrow$"),
    ("ssim_mean", 3, r"SSIM $\uparrow$"),
    ("lpips_mean", 3, r"LPIPS $\downarrow$"),
    ("depth_l1_mean", 2, r"Depth $L_1$ (cm) $\downarrow$"),
]
# mu-PSNR (mu-law, linear-HDR-domain metric) has no LDR/srgb counterpart -- only
# appended under the HDR methods, not the LDR ones.
RESULTS_REND_PER_SCENE_HDR_ONLY_METRIC = ("psnr_mu_mean", 2, r"PSNR-$\mu$ $\uparrow$")
# lower-is-better per metric field, same convention as FIELD_LOWER_IS_BETTER.
RESULTS_REND_PER_SCENE_LOWER_IS_BETTER = {
    "psnr_mean": False, "ssim_mean": False, "lpips_mean": True, "depth_l1_mean": True, "psnr_mu_mean": False,
}
# SplaTAM/Gaussian SLAM/Droid-W's published per-scene rendering metrics
# (PSNR/SSIM/LPIPS) -- "FAIL" marks a scene where the published run failed to
# track / diverged (same SplaTAM scenes as RESULTS_ATE_PER_SCENE_EXTERNAL["SplaTAM"]).
RESULTS_REND_PER_SCENE_EXTERNAL = {
    "SplaTAM": {
        "coffee": {"psnr_mean": "FAIL", "ssim_mean": "FAIL", "lpips_mean": "FAIL", "depth_l1_mean": "FAIL"},
        "small_city": {"psnr_mean": "FAIL", "ssim_mean": "FAIL", "lpips_mean": "FAIL", "depth_l1_mean": "FAIL"},
        "candles": {"psnr_mean": "FAIL", "ssim_mean": "FAIL", "lpips_mean": "FAIL", "depth_l1_mean": "FAIL"},
        "bottles": {"psnr_mean": 17.6700, "ssim_mean": 0.6753, "lpips_mean": 0.3987, "depth_l1_mean": 1.4297},
        "boxes": {"psnr_mean": 19.6567, "ssim_mean": 0.7477, "lpips_mean": 0.3277, "depth_l1_mean": 0.8924},
        "cabin": {"psnr_mean": 19.8333, "ssim_mean": 0.7477, "lpips_mean": 0.3963, "depth_l1_mean": 0.4290},
        "christmas": {"psnr_mean": 18.6567, "ssim_mean": 0.6493, "lpips_mean": 0.4703, "depth_l1_mean": 0.2488},
        "coat_rack": {"psnr_mean": 15.3833, "ssim_mean": 0.5933, "lpips_mean": 0.4767, "depth_l1_mean": 1.9216},
        "kitchen": {"psnr_mean": 22.2533, "ssim_mean": 0.7197, "lpips_mean": 0.5107, "depth_l1_mean": 1.9872},
        "nerdy_robot": {"psnr_mean": 20.4533, "ssim_mean": 0.8120, "lpips_mean": 0.2570, "depth_l1_mean": 0.4291},

    },
    "SplaTAM_HDR": {
        "bottles": {"psnr_mean": 14.18, "psnr_mu_mean": 18.97, "ssim_mean": 0.470, "lpips_mean": 0.562, "depth_l1_mean": 1.3389},
        "boxes": {"psnr_mean": 17.17, "psnr_mu_mean": 22.45, "ssim_mean": 0.617, "lpips_mean": 0.453, "depth_l1_mean": 0.6496},
        "cabin": {"psnr_mean": 16.36, "psnr_mu_mean": 20.97, "ssim_mean": 0.553, "lpips_mean": 0.601, "depth_l1_mean": 0.4933},
        "candles": {"psnr_mean": 17.72, "psnr_mu_mean": 17.57, "ssim_mean": 0.622, "lpips_mean": 0.481, "depth_l1_mean": 0.6121},
        "christmas": {"psnr_mean": 14.78, "psnr_mu_mean": 15.60, "ssim_mean": 0.438, "lpips_mean": 0.677, "depth_l1_mean": 0.2682},
        "coat_rack": {"psnr_mean": 14.44, "psnr_mu_mean": 17.93, "ssim_mean": 0.531, "lpips_mean": 0.535, "depth_l1_mean": 1.7579},
        "coffee": {"psnr_mean": 16.68, "psnr_mu_mean": 20.20, "ssim_mean": 0.598, "lpips_mean": 0.491, "depth_l1_mean": 0.8863},
        "kitchen": {"psnr_mean": 20.80, "psnr_mu_mean": 16.05, "ssim_mean": 0.620, "lpips_mean": 0.616, "depth_l1_mean": 1.8506},
        "nerdy_robot": {"psnr_mean": 17.69, "psnr_mu_mean": 21.76, "ssim_mean": 0.678, "lpips_mean": 0.399, "depth_l1_mean": 0.4478},
        "small_city": {"psnr_mean": 17.62, "psnr_mu_mean": 19.70, "ssim_mean": 0.681, "lpips_mean": 0.372, "depth_l1_mean": 1.5743},
    },
    "Gaussian SLAM": {
        "bottles": {"psnr_mean": 20.7064, "ssim_mean": 0.8015, "lpips_mean": 0.3598, "depth_l1_mean": 0.6641},
        "boxes": {"psnr_mean": 23.5431, "ssim_mean": 0.8470, "lpips_mean": 0.3197, "depth_l1_mean": 0.3983},
        "cabin": {"psnr_mean": 23.3470, "ssim_mean": 0.8348, "lpips_mean": 0.4085, "depth_l1_mean": 0.2756},
        "christmas": {"psnr_mean": 21.3350, "ssim_mean": 0.7775, "lpips_mean": 0.3880, "depth_l1_mean": 0.1598},
        "coat_rack": {"psnr_mean": 20.7959, "ssim_mean": 0.8283, "lpips_mean": 0.3352, "depth_l1_mean": 0.8758},
        "coffee": {"psnr_mean": 21.1641, "ssim_mean": 0.7907, "lpips_mean": 0.4074, "depth_l1_mean": 0.5097},
        "kitchen": {"psnr_mean": 21.4459, "ssim_mean": 0.7286, "lpips_mean": 0.4795, "depth_l1_mean": 0.9422},
        "nerdy_robot": {"psnr_mean": 23.3231, "ssim_mean": 0.8663, "lpips_mean": 0.3019, "depth_l1_mean": 0.3430},
        "small_city": {"psnr_mean": 21.1044, "ssim_mean": 0.7550, "lpips_mean": 0.4518, "depth_l1_mean": 0.8233},
    },
    "Gaussian SLAM_HDR": {
        "bottles": {"psnr_mean": 19.21, "psnr_mu_mean": 22.16, "ssim_mean": 0.727, "lpips_mean": 0.466, "depth_l1_mean": 0.745},
        "boxes": {"psnr_mean": 20.46, "psnr_mu_mean": 24.97, "ssim_mean": 0.751, "lpips_mean": 0.447, "depth_l1_mean": 0.399},
        "cabin": {"psnr_mean": 21.90, "psnr_mu_mean": 24.02, "ssim_mean": 0.782, "lpips_mean": 0.523, "depth_l1_mean": 0.262},
        "candles": {"psnr_mean": 18.38, "psnr_mu_mean": 16.89, "ssim_mean": 0.651, "lpips_mean": 0.650, "depth_l1_mean": 0.200},
        "christmas": {"psnr_mean": 20.38, "psnr_mu_mean": 16.48, "ssim_mean": 0.738, "lpips_mean": 0.516, "depth_l1_mean": 0.152},
        "coat_rack": {"psnr_mean": 19.47, "psnr_mu_mean": 21.16, "ssim_mean": 0.761, "lpips_mean": 0.446, "depth_l1_mean": 0.879},
        "coffee": {"psnr_mean": 19.95, "psnr_mu_mean": 21.89, "ssim_mean": 0.719, "lpips_mean": 0.525, "depth_l1_mean": 0.504},
        "kitchen": {"psnr_mean": 17.88, "psnr_mu_mean": 14.64, "ssim_mean": 0.593, "lpips_mean": 0.744, "depth_l1_mean": 0.936},
        "nerdy_robot": {"psnr_mean": 20.86, "psnr_mu_mean": 24.15, "ssim_mean": 0.800, "lpips_mean": 0.409, "depth_l1_mean": 0.324},
        "small_city": {"psnr_mean": 19.33, "psnr_mu_mean": 20.79, "ssim_mean": 0.682, "lpips_mean": 0.562, "depth_l1_mean": 0.855},
    },
    "Droid-W": {
        "bottles": {"psnr_mean": 17.0726, "ssim_mean": 0.5599, "lpips_mean": 0.5321, "depth_l1_mean": 0.2892},
        "boxes": {"psnr_mean": 19.4108, "ssim_mean": 0.6609, "lpips_mean": 0.4781, "depth_l1_mean": 0.2155},
        "cabin": {"psnr_mean": 19.9081, "ssim_mean": 0.6216, "lpips_mean": 0.5251, "depth_l1_mean": 0.2301},
        "candles": {"psnr_mean": 16.5971, "ssim_mean": 0.4498, "lpips_mean": 0.5870, "depth_l1_mean": 0.1270},
        "christmas": {"psnr_mean": 17.3412, "ssim_mean": 0.3696, "lpips_mean": 0.5636, "depth_l1_mean": 0.2237},
        "coat_rack": {"psnr_mean": 16.5019, "ssim_mean": 0.5555, "lpips_mean": 0.5404, "depth_l1_mean": 0.3507},
        "kitchen": {"psnr_mean": 21.8666, "ssim_mean": 0.3704, "lpips_mean": 0.5543, "depth_l1_mean": 0.3435},
        "nerdy_robot": {"psnr_mean": 18.6360, "ssim_mean": 0.6454, "lpips_mean": 0.5160, "depth_l1_mean": 0.1865},
        "small_city": {"psnr_mean": 19.7320, "ssim_mean": 0.5673, "lpips_mean": 0.4626, "depth_l1_mean": 0.3046},
        "coffee": {"psnr_mean": "FAIL", "ssim_mean": "FAIL", "lpips_mean": "FAIL", "depth_l1_mean": "FAIL"},
    },
    "Droid-W_HDR": {
        "bottles": {"psnr_mean": 15.5715, "psnr_mu_mean": 19.24, "ssim_mean": 0.4584, "lpips_mean": 0.5736, "depth_l1_mean": 0.3151},
        "boxes": {"psnr_mean": 17.1823, "psnr_mu_mean": 22.60, "ssim_mean": 0.5357, "lpips_mean": 0.5443, "depth_l1_mean": 0.1993},
        "cabin": {"psnr_mean": 17.3533, "psnr_mu_mean": 20.08, "ssim_mean": 0.5116, "lpips_mean": 0.6358, "depth_l1_mean": 0.2786},
        "candles": {"psnr_mean": 13.2939, "psnr_mu_mean": 18.44, "ssim_mean": 0.3400, "lpips_mean": 0.6361, "depth_l1_mean": 0.1323},
        "christmas": {"psnr_mean": 15.0668, "psnr_mu_mean": 17.89, "ssim_mean": 0.2939, "lpips_mean": 0.5735, "depth_l1_mean": 0.2106},
        "coat_rack": {"psnr_mean": 14.8401, "psnr_mu_mean": 17.78, "ssim_mean": 0.4373, "lpips_mean": 0.6222, "depth_l1_mean": 0.3368},
        "coffee": {"psnr_mean": 14.1051, "psnr_mu_mean": 16.93, "ssim_mean": 0.3859, "lpips_mean": 0.7669, "depth_l1_mean": 0.4039},
        "kitchen": {"psnr_mean": 18.4594, "psnr_mu_mean": 18.74, "ssim_mean": 0.2594, "lpips_mean": 0.6555, "depth_l1_mean": 0.2809},
        "nerdy_robot": {"psnr_mean": 16.1136, "psnr_mu_mean": 20.84, "ssim_mean": 0.5186, "lpips_mean": 0.5512, "depth_l1_mean": 0.1940},
        "small_city": {"psnr_mean": 17.8786, "psnr_mu_mean": 21.74, "ssim_mean": 0.4689, "lpips_mean": 0.5642, "depth_l1_mean": 0.3060},
    },
}


def _side_rank_color_map_by_value(vals_by_method, lower_is_better, colors):
    numeric_vals = [v for v in vals_by_method.values() if isinstance(v, (int, float))]
    distinct = sorted(set(numeric_vals), reverse=not lower_is_better)
    return {v: colors[i] for i, v in enumerate(distinct[:3])}


def rend_per_scene_table_latex(results, scene_order, scene_labels, caption, label):
    """Rendering metrics (PSNR/SSIM/LPIPS, plus PSNR-mu for the HDR methods) per
    scene, averaged across runs only (not across scenes, like ate_per_scene_table_
    latex) -- one column per scene, one row per (method, metric) pair, with the
    method label spanning its metric rows via \\multirow. Best-3 per (metric,
    column) are highlighted, ranked separately for the LDR side (red shades) and
    the HDR side (green shades) -- not pooled together like ate_per_scene_table_
    latex. Droid-W is excluded from both the ranking pool and from ever being
    colored itself (RESULTS_REND_PER_SCENE_UNRANKED_METHODS), same as in
    ate_per_scene_table_latex."""
    MEAN_COL = "__mean__"
    columns = scene_order + [MEAN_COL]

    def raw_value(method, field, scene):
        if method in RESULTS_REND_PER_SCENE_EXTERNAL:
            val = RESULTS_REND_PER_SCENE_EXTERNAL[method].get(scene, {}).get(field)
        else:
            key = RESULTS_TABLE_CONFIG_KEYS[method]
            val = results[key][scene][field]
        # depth_l1_mean is stored in meters (own results and the external dict
        # alike) -- convert to cm here, same as ate_mean in ate_per_scene_table_latex.
        if field == "depth_l1_mean" and isinstance(val, (int, float)):
            val = val * 100
        return val

    def mean_value(method, field):
        vals = [raw_value(method, field, s) for s in scene_order]
        numeric = [v for v in vals if isinstance(v, (int, float))]
        return sum(numeric) / len(numeric) if numeric else None

    def value_for_column(method, field, col):
        return mean_value(method, field) if col == MEAN_COL else raw_value(method, field, col)

    side_methods = {"ldr": RESULTS_REND_PER_SCENE_LDR_METHODS, "hdr": RESULTS_REND_PER_SCENE_HDR_METHODS}
    color_maps = {}  # (side, field, col) -> {value: color}
    for side, methods in side_methods.items():
        rankable_methods = [m for m in methods if m not in RESULTS_REND_PER_SCENE_UNRANKED_METHODS]
        for field, lower_is_better in RESULTS_REND_PER_SCENE_LOWER_IS_BETTER.items():
            for col in columns:
                vals_by_method = {m: value_for_column(m, field, col) for m in rankable_methods}
                color_maps[(side, field, col)] = _side_rank_color_map_by_value(
                    vals_by_method, lower_is_better, RANK_COLORS[side]
                )

    def fmt_cell(method, side, field, col, decimals):
        val = value_for_column(method, field, col)
        if val is None:
            return "-"
        if isinstance(val, str):
            return rf"\red{{{val}}}"
        color = color_maps[(side, field, col)].get(val) if method not in RESULTS_REND_PER_SCENE_UNRANKED_METHODS else None
        text = f"{val:.{decimals}f}"
        return rf"\cellcolor[HTML]{{{color}}}{text}" if color else text

    def method_label(method):
        # "<Base>_HDR" external rows (RESULTS_REND_PER_SCENE_EXTERNAL) display as
        # "<Base> (HDR)", reusing the base method's cite key, same as Vanilla
        # HDR/Ours (HDR) already do for our own rows.
        base = method[: -len("_HDR")] if method.endswith("_HDR") else method
        display = f"{base} (HDR)" if method.endswith("_HDR") else method
        cite_key = RESULTS_TABLE_CITE_KEYS.get(base)
        return rf"{display} \cite{{{cite_key}}}" if cite_key else display

    header = " & ".join(scene_labels[s] for s in scene_order) + r" & \textbf{Mean}"
    n_cols = len(scene_order) + 3  # Method + Metric + scenes + Mean
    lines = [
        r"% Requires \usepackage{multirow} (for \multirow) and \usepackage{arydshln}"
        r" (for \cdashline) in the preamble.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{ll%s}" % ("c" * (len(scene_order) + 1)),
        r"\toprule",
        r"Method & Metric & " + header + r" \\ \midrule",
    ]
    row_sequence = (
        [(m, "ldr", RESULTS_REND_PER_SCENE_METRICS) for m in RESULTS_REND_PER_SCENE_LDR_METHODS]
        + [(m, "hdr", RESULTS_REND_PER_SCENE_METRICS + [RESULTS_REND_PER_SCENE_HDR_ONLY_METRIC])
           for m in RESULTS_REND_PER_SCENE_HDR_METHODS]
    )
    for block_i, (method, side, metrics) in enumerate(row_sequence):
        if block_i > 0:
            prev_side = row_sequence[block_i - 1][1]
            # Solid rule only at the actual LDR -> HDR boundary (Ours (LDR) ->
            # Vanilla HDR); every other model-to-model gap is a dashed rule.
            rule = r"\cmidrule(l){1-%d}" if side != prev_side else r"\cdashline{1-%d}"
            lines.append(rule % n_cols)
        n_rows = len(metrics)
        for j, (field, decimals, metric_label) in enumerate(metrics):
            label_cell = r"\multirow{%d}{*}{%s}" % (n_rows, method_label(method)) if j == 0 else ""
            prefix = r"\rule{0pt}{2.2ex} " if (block_i > 0 and j == 0) else ""
            row_vals = [fmt_cell(method, side, field, col, decimals) for col in columns]
            lines.append(prefix + label_cell + " & " + metric_label + " & " + " & ".join(row_vals) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


# (model label, baseline CONFIG_DESC key, "+ our module" CONFIG_DESC key).
# Baseline = K (srgb_l1: vanilla MonoGS, plain L1 loss on tonemapped sRGB
# images, e.g. results/datasets_rawslam/boxes/boxes_srgb_l1). "+ Our module" =
# B (raw_l1_logexp: same plain L1 loss but on raw sensor data with the
# log-exposure reparameterization, e.g.
# results/datasets_rawslam/boxes/boxes_raw_l1_logexp).
ACROSS_MODELS_ROWS = [
    ("MonoGS", "K", "B"),
]


def _fmt_signed(val, decimals):
    if val is None:
        return "---"
    return f"{val:+.{decimals}f}"


def across_models_table_latex(results, scenes, field, decimals, scale, caption, label):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & Baseline & + Our module & Diff \\",
        r"\midrule",
    ]
    for model_label, baseline_key, ours_key in ACROSS_MODELS_ROWS:
        baseline_val = scene_mean_of_means(results, scenes, baseline_key, field)
        ours_val = scene_mean_of_means(results, scenes, ours_key, field)
        baseline_scaled = baseline_val * scale if baseline_val is not None else None
        ours_scaled = ours_val * scale if ours_val is not None else None
        diff = (
            ours_scaled - baseline_scaled
            if baseline_scaled is not None and ours_scaled is not None
            else None
        )
        lines.append(
            f"{model_label} & {_fmt_num(baseline_scaled, decimals)} & "
            f"{_fmt_num(ours_scaled, decimals)} & {_fmt_signed(diff, decimals)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def psnr_across_models_table_latex(results, scenes, caption, label):
    """Full rendering-metric comparison, Baseline (LDR) vs "+ Our module" (HDR),
    one row per (model, baseline_key, ours_key) in ACROSS_MODELS_ROWS. LDR side
    reports PSNR/SSIM/LPIPS; HDR side additionally leads with PSNR-mu (only
    defined for the raw/HDR config -- see table_psnr_mu.csv/build_results_csv.py),
    then plain PSNR/SSIM/LPIPS."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.1}",
        r"\newcolumntype{Y}{>{\centering\arraybackslash}X}",
        r"\begin{tabularx}{\linewidth}{l YYY YYYY}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{Baseline (LDR)}} & \multicolumn{4}{c}{\textbf{+ Our module (HDR)}} \\",
        r"\cmidrule(lr){2-4} \cmidrule(l){5-8}",
        r"\textbf{Model} ",
        r"& \begin{tabular}{@{}c@{}}\textbf{PSNR}\\$\uparrow$\end{tabular} ",
        r"& \begin{tabular}{@{}c@{}}\textbf{SSIM}\\$\uparrow$\end{tabular} ",
        r"& \begin{tabular}{@{}c@{}}\textbf{LPIPS}\\$\downarrow$\end{tabular} ",
        r"& \begin{tabular}{@{}c@{}}\textbf{PSNR-$\mu$}\\$\uparrow$\end{tabular} ",
        r"& \begin{tabular}{@{}c@{}}\textbf{PSNR}\\$\uparrow$\end{tabular} ",
        r"& \begin{tabular}{@{}c@{}}\textbf{SSIM}\\$\uparrow$\end{tabular} ",
        r"& \begin{tabular}{@{}c@{}}\textbf{LPIPS}\\$\downarrow$\end{tabular} \\",
        r"\midrule",
    ]
    for model_label, baseline_key, ours_key in ACROSS_MODELS_ROWS:
        baseline_psnr = scene_mean_of_means(results, scenes, baseline_key, "psnr_mean")
        baseline_ssim = scene_mean_of_means(results, scenes, baseline_key, "ssim_mean")
        baseline_lpips = scene_mean_of_means(results, scenes, baseline_key, "lpips_mean")
        ours_psnr_mu = scene_mean_of_means(results, scenes, ours_key, "psnr_mu_mean")
        ours_psnr = scene_mean_of_means(results, scenes, ours_key, "psnr_mean")
        ours_ssim = scene_mean_of_means(results, scenes, ours_key, "ssim_mean")
        ours_lpips = scene_mean_of_means(results, scenes, ours_key, "lpips_mean")
        cite_key = RESULTS_TABLE_CITE_KEYS.get(model_label)
        row_label = rf"{model_label} \cite{{{cite_key}}}" if cite_key else model_label
        lines.append(
            f"{row_label} & {_fmt_num(baseline_psnr, 2)} & {_fmt_num(baseline_ssim, 3)} & "
            f"{_fmt_num(baseline_lpips, 3)} & {_fmt_num(ours_psnr_mu, 2)} & "
            f"{_fmt_num(ours_psnr, 2)} & {_fmt_num(ours_ssim, 3)} & {_fmt_num(ours_lpips, 3)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# Literal reference numbers for external methods (not in results.csv, so not
# derivable from compute_results) -- provided directly for the combined
# per-model LDR/HDR table (table_results_per_model_latex.txt). MonoGS is
# deliberately absent: it's computed dynamically from results.csv (config K =
# LDR baseline, config B = "+ Our module" HDR), same as ACROSS_MODELS_ROWS
# elsewhere in this file. ate_fail = number of scene tracking failures on the
# LDR/Baseline side (the \textsuperscript{(\red{N})} marker); values are kept
# as literal strings (not floats formatted via _fmt_num) so they reproduce
# exactly, including mixed decimal precision like SplaTAM's "0.5176".
RESULTS_PER_MODEL_EXTERNAL = {
    "SplaTAM": {
        "label": r"SplaTAM \cite{splatam}",
        "ate_fail": 3,
        "ldr": {"ate_cm": "89.29", "psnr": "19.15", "ssim": "0.708", "lpips": "0.404"},
        "hdr": {"ate_cm": "54.26", "psnr": "16.76", "ssim": "0.581", "lpips": "0.518", "psnr_mu": "19.12"},
    },
    "Gaussian SLAM": {
        "label": r"Gaussian SLAM \cite{gaussianslam}",
        "ate_fail": 1,
        "ldr": {"ate_cm": "86.94", "psnr": "21.86", "ssim": "0.803", "lpips": "0.384"},
        "hdr": {"ate_cm": "57.28", "psnr": "19.78", "ssim": "0.720", "lpips": "0.529", "psnr_mu": "20.68"},
    },
    "Droid-W": {
        "label": r"Droid-W \cite{droidw}",
        "ate_fail": 1,
        "ldr": {"ate_cm": "16.30", "psnr": "18.87", "ssim": "0.540", "lpips": "0.528"},
        "hdr": {"ate_cm": "16.46", "psnr": "16.16", "ssim": "0.426", "lpips": "0.619", "psnr_mu": "19.95"},
    },
    "ORB-SLAM2": {
        "label": r"ORB-SLAM2$^\dagger$ \cite{orbslam2}",
        "ate_fail": 0,
        # Sparse feature-based pipeline -- no 3DGS rendering module, no PSNR/SSIM/LPIPS/PSNR-mu.
        "ldr": {"ate_cm": "4.00"},
        "hdr": {"ate_cm": "4.40"},
    },
}
RESULTS_PER_MODEL_ROW_ORDER = ["MonoGS", "SplaTAM", "Gaussian SLAM", "Droid-W", "ORB-SLAM2"]


def results_per_model_table_latex(results, scenes, caption, label):
    """Combined tracking (ATE RMSE) + rendering (PSNR/SSIM/LPIPS/PSNR-mu) table,
    one model per multirow(2) block: an LDR (Baseline) row and an HDR (+ Our
    module) row. MonoGS is computed live from results.csv; every other model
    comes from the literal RESULTS_PER_MODEL_EXTERNAL figures. PSNR-mu has no
    LDR counterpart -- always "-" there. A dashed rule separates every model
    block (including Gaussian SLAM / Droid-W)."""

    def monogs_side(key, want_psnr_mu):
        ate = scene_mean_of_means(results, scenes, key, "ate_mean")
        psnr = scene_mean_of_means(results, scenes, key, "psnr_mean")
        ssim = scene_mean_of_means(results, scenes, key, "ssim_mean")
        lpips = scene_mean_of_means(results, scenes, key, "lpips_mean")
        cells = [
            _fmt_num(ate * 100, 2) if ate is not None else "-",
            _fmt_num(psnr, 2),
            _fmt_num(ssim, 3),
            _fmt_num(lpips, 3),
        ]
        if want_psnr_mu:
            psnr_mu = scene_mean_of_means(results, scenes, key, "psnr_mu_mean")
            cells.append(_fmt_num(psnr_mu, 2))
        else:
            cells.append("-")
        return cells

    def external_side(model, side):
        vals = RESULTS_PER_MODEL_EXTERNAL[model][side]
        return [
            vals.get("ate_cm", "-"),
            vals.get("psnr", "-"),
            vals.get("ssim", "-"),
            vals.get("lpips", "-"),
            vals.get("psnr_mu", "-") if side == "hdr" else "-",
        ]

    lines = [
        r"% Requires \usepackage{multirow} (for \multirow) and \usepackage{arydshln}"
        r" (for \cdashline) in the preamble.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Model & & "
        r"\begin{tabular}[c]{@{}c@{}}ATE RMSE\\(cm) $\downarrow$\end{tabular} & "
        r"\begin{tabular}[c]{@{}c@{}}PSNR\\(dB) $\uparrow$\end{tabular} & "
        r"SSIM $\uparrow$ & LPIPS $\downarrow$ & "
        r"\begin{tabular}[c]{@{}c@{}}PSNR-$\mu$\\(dB) $\uparrow$\end{tabular} \\",
        r"\midrule",
    ]
    for i, model in enumerate(RESULTS_PER_MODEL_ROW_ORDER):
        if i > 0:
            lines.append(r"\cdashline{1-7}")
        if model == "MonoGS":
            model_label = r"MonoGS \cite{monogs}"
            ldr_cells = monogs_side("K", want_psnr_mu=False)
            hdr_cells = monogs_side("B", want_psnr_mu=True)
            ate_fail = 0
        else:
            entry = RESULTS_PER_MODEL_EXTERNAL[model]
            model_label = entry["label"]
            ldr_cells = external_side(model, "ldr")
            hdr_cells = external_side(model, "hdr")
            ate_fail = entry["ate_fail"]
        if ate_fail:
            ldr_cells[0] = rf"{ldr_cells[0]}\textsuperscript{{(\red{{{ate_fail}}})}}"
        lines.append(r"\multirow{2}{*}{%s} & LDR & %s \\" % (model_label, " & ".join(ldr_cells)))
        lines.append(" & HDR & " + " & ".join(hdr_cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


PAGE_TEMPLATE = """<title>l1_reinhard + logexp -- ATE &amp; PSNR by scene</title>
<style>
  :root {{
    --bg: #f3f5f6; --surface: #ffffff; --surface-2: #eef1f2; --text: #171b1e;
    --text-muted: #5c6870; --border: #dde2e5; --accent: #0f6e64; --accent-soft: #e2f1ee;
    --raw-chip: #8a5a2b; --raw-chip-bg: #f6ead9; --srgb-chip: #3958a5; --srgb-chip-bg: #e6ebf8;
    --zero: #b8bfc4;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #14181a; --surface: #1b2023; --surface-2: #21272a; --text: #e7ebec;
      --text-muted: #8b969c; --border: #2c3336; --accent: #3fcabb; --accent-soft: #163430;
      --raw-chip: #e0b27a; --raw-chip-bg: #3a2f1c; --srgb-chip: #9ab2ec; --srgb-chip-bg: #1e2740;
      --zero: #4a5257;
    }}
  }}
  :root[data-theme="dark"] {{
    --bg: #14181a; --surface: #1b2023; --surface-2: #21272a; --text: #e7ebec;
    --text-muted: #8b969c; --border: #2c3336; --accent: #3fcabb; --accent-soft: #163430;
    --raw-chip: #e0b27a; --raw-chip-bg: #3a2f1c; --srgb-chip: #9ab2ec; --srgb-chip-bg: #1e2740;
    --zero: #4a5257;
  }}
  :root[data-theme="light"] {{
    --bg: #f3f5f6; --surface: #ffffff; --surface-2: #eef1f2; --text: #171b1e;
    --text-muted: #5c6870; --border: #dde2e5; --accent: #0f6e64; --accent-soft: #e2f1ee;
    --raw-chip: #8a5a2b; --raw-chip-bg: #f6ead9; --srgb-chip: #3958a5; --srgb-chip-bg: #e6ebf8;
    --zero: #b8bfc4;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, "IBM Plex Sans", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    padding: 2.5rem 1.5rem 4rem;
  }}
  .page {{ max-width: 1180px; margin: 0 auto; }}
  header.title-block {{ margin-bottom: 2.25rem; }}
  .eyebrow {{
    font-size: 0.72rem; letter-spacing: 0.11em; text-transform: uppercase;
    color: var(--accent); font-weight: 600; margin: 0 0 0.6rem;
  }}
  h1 {{
    font-size: 1.75rem; line-height: 1.25; margin: 0 0 0.5rem; text-wrap: balance;
    font-weight: 650; letter-spacing: -0.01em;
  }}
  .subtitle {{ color: var(--text-muted); font-size: 0.98rem; max-width: 62ch; line-height: 1.5; margin: 0; }}
  .filter-strip {{ margin-top: 1.1rem; display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }}
  .filter-strip .pill {{
    font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace;
    font-size: 0.78rem; background: var(--accent-soft); color: var(--accent);
    border: 1px solid color-mix(in srgb, var(--accent) 35%, transparent);
    padding: 0.28rem 0.6rem; border-radius: 4px;
  }}
  section.block {{ margin-top: 2.75rem; }}
  .block-head {{
    display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
    margin-bottom: 0.9rem; border-bottom: 1px solid var(--border); padding-bottom: 0.6rem;
  }}
  .block-head h2 {{ font-size: 1.05rem; margin: 0; font-weight: 650; letter-spacing: -0.005em; }}
  .block-head .metric-note {{
    font-size: 0.8rem; color: var(--text-muted);
    font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace;
  }}
  .table-scroll {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 8px; background: var(--surface); }}
  table {{ border-collapse: collapse; width: 100%; min-width: 920px; font-variant-numeric: tabular-nums; }}
  thead th {{
    position: sticky; top: 0; background: var(--surface-2); text-align: right;
    font-size: 0.74rem; font-weight: 600; color: var(--text-muted); text-transform: uppercase;
    letter-spacing: 0.04em; padding: 0.65rem 0.85rem; border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  thead th.cfgcol {{ text-align: left; left: 0; z-index: 2; }}
  thead th.totalcol {{ text-align: right; color: var(--text); }}
  tbody td {{
    padding: 0.55rem 0.85rem; text-align: right; border-bottom: 1px solid var(--border);
    white-space: nowrap; font-size: 0.88rem;
  }}
  tbody tr:last-child td {{ border-bottom: none; }}
  td.cfgcol {{
    text-align: left; background: var(--surface); position: sticky; left: 0;
    display: flex; align-items: center; gap: 0.4rem; white-space: nowrap;
  }}
  .key {{
    font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace;
    font-weight: 700; color: var(--accent); background: var(--accent-soft); border-radius: 4px;
    width: 1.35rem; height: 1.35rem; display: inline-flex; align-items: center; justify-content: center;
    font-size: 0.78rem; flex-shrink: 0;
  }}
  .tag {{
    font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace;
    font-size: 0.72rem; color: var(--text-muted); background: var(--surface-2);
    border: 1px solid var(--border); border-radius: 3px; padding: 0.1rem 0.4rem;
  }}
  .tag.cs-raw {{ color: var(--raw-chip); background: var(--raw-chip-bg); border-color: transparent; }}
  .tag.cs-srgb {{ color: var(--srgb-chip); background: var(--srgb-chip-bg); border-color: transparent; }}
  .val {{ font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace; font-size: 0.9rem; }}
  .pm {{
    font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace;
    font-size: 0.78rem; color: var(--text-muted); margin-left: 0.15rem;
  }}
  .n {{ display: block; font-size: 0.65rem; color: var(--text-muted); margin-top: 0.1rem; }}
  .na {{ color: var(--zero); font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace; }}
  td.best {{ background: var(--accent-soft); }}
  td.best .val {{ color: var(--accent); font-weight: 700; }}
  td.zero {{ color: var(--zero); font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace; }}
  tr.totalrow td {{ font-weight: 700; background: var(--surface-2); border-top: 2px solid var(--border); }}
  td.totalcol, th.totalcol {{ border-left: 1px solid var(--border); background: var(--surface-2); }}
  .legend {{ margin-top: 0.85rem; display: flex; flex-wrap: wrap; gap: 1.1rem; font-size: 0.78rem; color: var(--text-muted); }}
  .legend .swatch {{
    display: inline-block; width: 0.7rem; height: 0.7rem; border-radius: 2px;
    background: var(--accent-soft); border: 1px solid color-mix(in srgb, var(--accent) 40%, transparent);
    vertical-align: -1px; margin-right: 0.35rem;
  }}
  footer {{
    margin-top: 3rem; padding-top: 1.25rem; border-top: 1px solid var(--border);
    font-size: 0.78rem; color: var(--text-muted); line-height: 1.6;
  }}
  footer code {{
    font-family: ui-monospace, "IBM Plex Mono", "SF Mono", Menlo, Consolas, monospace;
    background: var(--surface-2); padding: 0.1rem 0.35rem; border-radius: 3px;
  }}
</style>
<div class="page">
  <header class="title-block">
    <p class="eyebrow">MyMonoGS &middot; datasets_rawslam</p>
    <h1>ATE RMSE and PSNR across gradient-loss configurations</h1>
    <p class="subtitle">
      Every run under <code>results/datasets_rawslam</code> (experiments/ subfolders excluded)
      restricted to <strong>loss = l1_reinhard</strong> and <strong>use_logexp = true</strong>,
      split into seven configurations by color space, perceptual transform, SSIM term and
      gradient weighting. Cells show mean +/- std across repeated runs of the same config; the
      best value in each scene column is highlighted.
    </p>
    <div class="filter-strip">
      <span class="pill">A/B, K/L: plain l1 (raw/srgb)</span>
      <span class="pill">E: raw plain l1, color MLP head</span>
      <span class="pill">C/D, M/N: l1_reinhard, no-logexp / logexp (raw/srgb)</span>
      <span class="pill">F-J, O-Q: l1_reinhard + logexp, perc/ssim/gw variants</span>
    </div>
  </header>

  <section class="block" id="ate">
    <div class="block-head"><h2>ATE RMSE -- lower is better</h2><span class="metric-note">meters</span></div>
    <div class="table-scroll">{ate_table}</div>
    <div class="legend">
      <span><span class="swatch"></span>best (lowest) value per scene</span>
      <span><span class="na">-</span>&nbsp; no completed run for this combination</span>
    </div>
  </section>

  <section class="block" id="psnr">
    <div class="block-head"><h2>PSNR -- higher is better</h2><span class="metric-note">dB</span></div>
    <div class="table-scroll">{psnr_table}</div>
    <div class="legend">
      <span><span class="swatch"></span>best (highest) value per scene</span>
      <span><span class="na">-</span>&nbsp; no completed run for this combination</span>
    </div>
  </section>

  <section class="block" id="ssim">
    <div class="block-head"><h2>SSIM -- higher is better</h2><span class="metric-note">0-1</span></div>
    <div class="table-scroll">{ssim_table}</div>
    <div class="legend">
      <span><span class="swatch"></span>best (highest) value per scene</span>
      <span><span class="na">-</span>&nbsp; no completed run for this combination</span>
    </div>
  </section>

  <section class="block" id="lpips">
    <div class="block-head"><h2>LPIPS -- lower is better</h2><span class="metric-note">0-1</span></div>
    <div class="table-scroll">{lpips_table}</div>
    <div class="legend">
      <span><span class="swatch"></span>best (lowest) value per scene</span>
      <span><span class="na">-</span>&nbsp; no completed run for this combination</span>
    </div>
  </section>

  <section class="block" id="psnr_mu">
    <div class="block-head"><h2>PSNR-mu (mu-law, mu=5000) -- higher is better</h2><span class="metric-note">dB</span></div>
    <div class="table-scroll">{psnr_mu_table}</div>
    <div class="legend">
      <span><span class="swatch"></span>best (highest) value per scene</span>
      <span><span class="na">-</span>&nbsp; not an HDR/raw config, or not yet re-evaluated with post_evaluation.py</span>
    </div>
  </section>

  <section class="block" id="counts">
    <div class="block-head"><h2>Run counts per config &amp; scene</h2><span class="metric-note">n runs</span></div>
    <div class="table-scroll">{count_table}</div>
  </section>

  <footer>
    Source: <code>results/results.csv</code>, generated from each run's
    <code>psnr/after_opt/final_result.json</code> (PSNR/SSIM/LPIPS/PSNR-mu) and
    <code>plot/stats_final.json</code> (ATE RMSE). Regenerate with
    <code>python scripts/generate_config_report.py</code>.<br/>
    <strong>PSNR-mu</strong> is only ever present for HDR/raw configs (A-J, R, S) --
    it needs the linear HDR render/gt pair, which LDR/srgb runs don't have -- and only
    once that run's <code>psnr/after_opt/final_result.json</code> has been (re)computed
    with mu-law PSNR support, e.g. via <code>run_al_posteval.py</code>. Cells are blank
    otherwise.<br/>
    <strong>ssim n/a</strong> (A, B, E, G, K, L, M, N): the <code>use_ssim</code> key is absent
    from <code>config.yml</code> entirely. <strong>ssim -</strong> (C, D, F, H, P, Q):
    <code>use_ssim: false</code> (implicit default or, for P/Q, set explicitly -- the
    <code>_ssimFalse</code> runs). <strong>ssim +</strong> (I, J): <code>use_ssim: true</code>
    is set explicitly. Note that the pre-existing <code>_gw</code>/<code>_gw_max</code>-named
    folders without an explicit <code>use_ssim</code> key store <code>use_grad_weight: true</code>,
    not the string <code>max_grad_weight</code>, so they don't match G/N.
    <strong>C, M</strong> are the l1_reinhard no-logexp baselines: <code>use_logexp</code> is
    absent or false in <code>pipeline_params</code> (configs <code>_l1reinhard.yaml</code> and
    <code>_raw_l1reinhard.yaml</code>).
    <strong>A, B, K, L</strong> use plain <code>l1</code> loss (no reinhard tonemapping, no
    <code>Training.loss</code> key at all -- <code>df.loss</code> is NaN): <code>_raw_l1.yaml</code>
    / raw+logexp (A/B) and <code>_logexp.yaml</code> / srgb no-logexp (K/L).
    <strong>E</strong> is <code>_raw_l1_mlp.yaml</code>: same plain-l1 raw baseline as A, but
    with a per-pixel color MLP head (<code>pipeline_params.use_mlp: true</code>) instead of
    per-Gaussian color.
  </footer>
</div>
"""


def main():
    df = pd.read_csv(RESULTS_CSV)

    # Short-sequence runs (Dataset.short set -- see build_results_csv.py) evaluate a
    # much shorter, easier excerpt of the sequence than the full run, so pooling them
    # into the same per-(config, scene) mean as full-sequence runs would skew it.
    # Exclude them from every aggregate table below; they still exist as individual
    # rows in results.csv and can still be evaluated/backfilled by run_al_posteval.py.
    if "is_short" in df.columns:
        n_short = int(df["is_short"].sum())
        if n_short:
            print(f"Excluding {n_short} short-sequence run(s) from aggregate tables")
        df = df[~df["is_short"]]

    scenes = sorted(df["scene"].unique())
    scene_labels = {s: s.replace("_", " ") for s in scenes}

    results = compute_results(df, scenes)
    best_ate = best_per_scene(results, scenes, "ate_mean", pick_min=True)
    best_psnr = best_per_scene(results, scenes, "psnr_mean", pick_min=False)
    best_ssim = best_per_scene(results, scenes, "ssim_mean", pick_min=False)
    best_lpips = best_per_scene(results, scenes, "lpips_mean", pick_min=True)
    best_psnr_mu = best_per_scene(results, scenes, "psnr_mu_mean", pick_min=False)

    ate_table = build_metric_table(results, scenes, scene_labels, "ate", 3, best_ate)
    psnr_table = build_metric_table(results, scenes, scene_labels, "psnr", 2, best_psnr)
    ssim_table = build_metric_table(results, scenes, scene_labels, "ssim", 3, best_ssim)
    lpips_table = build_metric_table(results, scenes, scene_labels, "lpips", 3, best_lpips)
    psnr_mu_table = build_metric_table(results, scenes, scene_labels, "psnr_mu", 2, best_psnr_mu)
    count_table = build_count_table(results, scenes, scene_labels)

    out_dir = os.path.dirname(RESULTS_CSV)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_ate_rmse.csv"), ["ate_mean"], add_summary=True)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_psnr.csv"), ["psnr_mean"], add_summary=True)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_ssim.csv"), ["ssim_mean"], add_summary=True)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_lpips.csv"), ["lpips_mean"], add_summary=True)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_psnr_mu.csv"), ["psnr_mu_mean"], add_summary=True)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_run_counts.csv"), ["n"])

    ablation_stats = compute_ablation_stats(results, scenes)
    save_ablation_csv(ablation_stats, os.path.join(out_dir, "table_ablation.csv"))
    ablation_txt_path = os.path.join(out_dir, "table_ablation_latex.txt")
    with open(ablation_txt_path, "w") as f:
        f.write(ablation_latex(ablation_stats))
    ablation_per_scene_txt_path = os.path.join(out_dir, "table_ablation_latex_per_scene.txt")
    with open(ablation_per_scene_txt_path, "w") as f:
        f.write(ablation_latex_per_scene(results, scenes, scene_labels))
    results_txt_path = os.path.join(out_dir, "table_results.txt")
    with open(results_txt_path, "w") as f:
        f.write(results_table_latex(ablation_stats))

    ate_per_scene_txt_path = os.path.join(out_dir, "table_results_ate_across_models_per_scene.txt")
    with open(ate_per_scene_txt_path, "w") as f:
        f.write(ate_per_scene_table_latex(
            results, RESULTS_PER_SCENE_ORDER, scene_labels,
            r"ATE RMSE (cm, $\downarrow$) per scene, averaged across runs only. The "
            r"\colorbox[HTML]{99E4B0}{first}, \colorbox[HTML]{d8fcdb}{second} and "
            r"\colorbox[HTML]{fffbda}{third} best results are highlighted across "
            r"both HDR and LDR, while the results from DROID-W and ORB-SLAM2 are "
            r"excluded from the ranking as they should be seen as \textbf{external "
            r"feature-based tracking references rather than direct photometric 3DGS "
            r"baselines.}",
            "tab:results_ate_per_scene",
        ))

    rend_per_scene_txt_path = os.path.join(out_dir, "table_results_rend_across_models_per_scene.txt")
    with open(rend_per_scene_txt_path, "w") as f:
        f.write(rend_per_scene_table_latex(
            results, RESULTS_PER_SCENE_ORDER, scene_labels,
            r"Rendering metrics (PSNR, SSIM, LPIPS, Depth $L_1$ (cm), and $\mu$-PSNR "
            r"for the HDR pipeline) per scene, averaged across runs only.",
            "tab:results_rend_per_scene",
        ))

    ate_across_path = os.path.join(out_dir, "table_ate_across_models_latex.txt")
    with open(ate_across_path, "w") as f:
        f.write(across_models_table_latex(
            results, scenes, "ate_mean", 2, 100,
            r"Mean ATE RMSE (cm) $\downarrow$ across all scenes and runs.",
            "tab:ate_across_models",
        ))
    psnr_across_path = os.path.join(out_dir, "table_psnr_across_models_latex.txt")
    with open(psnr_across_path, "w") as f:
        f.write(psnr_across_models_table_latex(
            results, scenes,
            r"Tracking and Rendering performance across SLAM frameworks trained "
            r"over LDR and HDR images.",
            "tab:psnr_across_models",
        ))

    per_model_path = os.path.join(out_dir, "table_results_per_model_latex.txt")
    with open(per_model_path, "w") as f:
        f.write(results_per_model_table_latex(
            results, scenes,
            r"Tracking (ATE RMSE) and rendering (PSNR, SSIM, LPIPS, PSNR-$\mu$) "
            r"metrics across all scenes and runs, comparing each SLAM framework's "
            r"LDR baseline against our HDR module. Numbers in red superscript "
            r"\textsuperscript{(\red{N})} indicate the number of scene tracking "
            r"failures; the mean is computed among the succeeding runs. "
            r"$^\dagger$As a sparse feature-based pipeline, ORB-SLAM2 omits our "
            r"3DGS rendering module and its ``+ Our Module'' results reflect only "
            r"our HDR adaptation.",
            "tab:results_per_model",
        ))

    html = PAGE_TEMPLATE.format(
        ate_table=ate_table, psnr_table=psnr_table,
        ssim_table=ssim_table, lpips_table=lpips_table,
        psnr_mu_table=psnr_mu_table,
        count_table=count_table,
    )
    with open(REPORT_HTML, "w") as f:
        f.write(html)

    print(f"Wrote {REPORT_HTML}")
    print(f"Wrote {os.path.join(out_dir, 'table_ate_rmse.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_psnr.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_ssim.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_lpips.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_psnr_mu.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_run_counts.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_ablation.csv')}")
    print(f"Wrote {ablation_txt_path}")
    print(f"Wrote {ablation_per_scene_txt_path}")
    print(f"Wrote {results_txt_path}")
    print(f"Wrote {ate_per_scene_txt_path}")
    print(f"Wrote {rend_per_scene_txt_path}")
    print(f"Wrote {ate_across_path}")
    print(f"Wrote {psnr_across_path}")
    print(f"Wrote {per_model_path}")


if __name__ == "__main__":
    main()
