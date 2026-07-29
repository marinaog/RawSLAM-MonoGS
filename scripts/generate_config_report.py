#!/usr/bin/env python3
"""Generate ATE RMSE / PSNR tables (mean +/- std, one column per scene) for
configurations A-Q plus R/S (raw/srgb x loss x logexp x perceptual/ssim/grad-weight
variants, plus the color-MLP run E), and a run-count table.

Reads results/results.csv (built by build_results_csv.py) and writes:
    results/table_ate_rmse.csv
    results/table_psnr.csv
    results/table_ssim.csv
    results/table_lpips.csv
    results/table_run_counts.csv
    results/table_ablation.csv        (2x2 L1-Reinhard x log-reparam ablation, LDR/HDR)
    results/table_ablation_latex.txt  (same ablation table, formatted as LaTeX)
    results/table_ablation_latex_per_scene.txt  (same ablation configs, ATE RMSE
                                                  broken out one column per scene,
                                                  HDR/LDR as row groups instead of
                                                  side-by-side column groups)
    results/table_results.txt  (headline comparison vs. SplaTAM/Gaussian SLAM plus
                                 our LDR/HDR configs, formatted as LaTeX)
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
            row[scene] = {
                "ate_mean": ate.mean() if len(ate) else None,
                "ate_std": ate.std() if len(ate) > 1 else None,
                "psnr_mean": psnr.mean() if len(psnr) else None,
                "psnr_std": psnr.std() if len(psnr) > 1 else None,
                "ssim_mean": ssim.mean() if len(ssim) else None,
                "ssim_std": ssim.std() if len(ssim) > 1 else None,
                "lpips_mean": lpips.mean() if len(lpips) else None,
                "lpips_std": lpips.std() if len(lpips) > 1 else None,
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
                stats[key] = {
                    "ate_cm": ate_m * 100 if ate_m is not None else None,
                    "psnr": scene_mean_of_means(results, scenes, key, "psnr_mean"),
                    "ssim": scene_mean_of_means(results, scenes, key, "ssim_mean"),
                    "lpips": scene_mean_of_means(results, scenes, key, "lpips_mean"),
                }
    return stats


def save_ablation_csv(stats, path):
    cols = ["l1_reinhard", "log_reparam", "ldr_config", "ldr_ate_rmse_cm",
            "ldr_psnr", "ldr_ssim", "ldr_lpips",
            "hdr_config", "hdr_ate_rmse_cm", "hdr_psnr", "hdr_ssim", "hdr_lpips"]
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
        rows.append(row)

    # Blank separator then sub-ablation section
    rows.append({c: "" for c in cols})
    rows.append({"l1_reinhard": "L_SSIM", "log_reparam": "Weight",
                 "ldr_config": "log. param. + L1-Reinhard (LDR)", "ldr_ate_rmse_cm": "",
                 "ldr_psnr": "", "ldr_ssim": "", "ldr_lpips": "",
                 "hdr_config": "log. param. + L1-Reinhard (HDR)", "hdr_ate_rmse_cm": "",
                 "hdr_psnr": "", "hdr_ssim": "", "hdr_lpips": ""})
    for ssim_label, weight_label, ldr_key, hdr_key in SSIM_WEIGHT_ROWS:
        row = {"l1_reinhard": ssim_label, "log_reparam": weight_label}
        for group, key in (("ldr", ldr_key), ("hdr", hdr_key)):
            s = stats[key]
            row[f"{group}_config"] = key
            row[f"{group}_ate_rmse_cm"] = s["ate_cm"]
            row[f"{group}_psnr"] = s["psnr"]
            row[f"{group}_ssim"] = s["ssim"]
            row[f"{group}_lpips"] = s["lpips"]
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
FIELD_LOWER_IS_BETTER = {"ate_cm": True, "psnr": False, "ssim": False, "lpips": True}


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
    return [
        _fmt_num_colored(s["ate_cm"], 2, color_maps[(side, "ate_cm")].get(s["ate_cm"])),
        _fmt_num_colored(s["psnr"], 2, color_maps[(side, "psnr")].get(s["psnr"])),
        _fmt_num_colored(s["ssim"], 3, color_maps[(side, "ssim")].get(s["ssim"])),
        _fmt_num_colored(s["lpips"], 3, color_maps[(side, "lpips")].get(s["lpips"])),
    ]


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
        r"\begin{tabular}{cccccccccccc}",
        r"\toprule",
        r"\multicolumn{4}{c}{\textbf{Config}} & \multicolumn{4}{c}{\textbf{LDR}} & \multicolumn{4}{c}{\textbf{HDR}} \\",
        r"\cmidrule(lr){1-4} \cmidrule(lr){5-8} \cmidrule(lr){9-12}",
        r"+ Weight & + $L_{\text{SSIM}}$ & + L1-Reinhard & + log reparam. & ATE RMSE (cm)$\downarrow$ & PSNR (dB)$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ & ATE RMSE (cm)$\downarrow$ & PSNR (dB)$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ \\ \midrule",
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
            line += r" \cdashline{1-12}"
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
# term. Q and R are our best LDR and HDR configs.
RESULTS_TABLE_CONFIG_KEYS = {
    "MonoGS": "K",
    "Ours (LDR)": "Q",
    "Vanilla HDR": "A",
    "Ours (HDR)": "R",
}
RESULTS_TABLE_LDR_ROWS = ["MonoGS", "SplaTAM", "Gaussian SLAM", "Ours (LDR)"]
RESULTS_TABLE_HDR_ROWS = ["Vanilla HDR", "Ours (HDR)"]
# Published numbers for other methods (not in results.csv) -- never highlighted.
RESULTS_TABLE_EXTERNAL_STATS = {
    "SplaTAM": {"ate_cm": 89.29, "psnr": 19.1540, "ssim": 0.7077, "lpips": 0.404},
    "Gaussian SLAM": {"ate_cm": 86.93, "psnr": 21.8694, "ssim": 0.8033, "lpips": 0.3835},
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
        return [
            _fmt_num_colored(s["ate_cm"], 2, color_map.get("ate_cm", {}).get(s["ate_cm"])),
            _fmt_num_colored(s["psnr"], 2, color_map.get("psnr", {}).get(s["psnr"])),
            _fmt_num_colored(s["ssim"], 3, color_map.get("ssim", {}).get(s["ssim"])),
            _fmt_num_colored(s["lpips"], 3, color_map.get("lpips", {}).get(s["lpips"])),
        ]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\renewcommand{\arraystretch}{1.1}",
        r"\footnotesize",
        r"\newcolumntype{Y}{>{\centering\arraybackslash}X}",
        r"\begin{tabularx}{0.8\linewidth}{l Y Y Y Y}",
        r"\toprule",
        r" & \begin{tabular}{@{}c@{}} \textbf{ATE} \\ (cm) $\downarrow$\end{tabular} ",
        r" & \begin{tabular}{@{}c@{}}\textbf{PSNR} \\ (dB) $\uparrow$\end{tabular} ",
        r" & \begin{tabular}{@{}c@{}}\textbf{SSIM} \\ $\uparrow$\end{tabular} ",
        r" & \begin{tabular}{@{}c@{}}\textbf{LPIPS} \\ $\downarrow$\end{tabular} \\ \midrule",
    ]
    for row in RESULTS_TABLE_LDR_ROWS:
        lines.append(row + " & " + " & ".join(row_cells(row)) + r" \\")
    lines.append(r"\cdashline{1-5}")
    for row in RESULTS_TABLE_HDR_ROWS:
        lines.append(row + " & " + " & ".join(row_cells(row)) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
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

  <section class="block" id="counts">
    <div class="block-head"><h2>Run counts per config &amp; scene</h2><span class="metric-note">n runs</span></div>
    <div class="table-scroll">{count_table}</div>
  </section>

  <footer>
    Source: <code>results/results.csv</code>, generated from each run's
    <code>psnr/after_opt/final_result.json</code> (PSNR/SSIM/LPIPS) and
    <code>plot/stats_final.json</code> (ATE RMSE). Regenerate with
    <code>python scripts/generate_config_report.py</code>.<br/>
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
    scenes = sorted(df["scene"].unique())
    scene_labels = {s: s.replace("_", " ") for s in scenes}

    results = compute_results(df, scenes)
    best_ate = best_per_scene(results, scenes, "ate_mean", pick_min=True)
    best_psnr = best_per_scene(results, scenes, "psnr_mean", pick_min=False)
    best_ssim = best_per_scene(results, scenes, "ssim_mean", pick_min=False)
    best_lpips = best_per_scene(results, scenes, "lpips_mean", pick_min=True)

    ate_table = build_metric_table(results, scenes, scene_labels, "ate", 3, best_ate)
    psnr_table = build_metric_table(results, scenes, scene_labels, "psnr", 2, best_psnr)
    ssim_table = build_metric_table(results, scenes, scene_labels, "ssim", 3, best_ssim)
    lpips_table = build_metric_table(results, scenes, scene_labels, "lpips", 3, best_lpips)
    count_table = build_count_table(results, scenes, scene_labels)

    out_dir = os.path.dirname(RESULTS_CSV)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_ate_rmse.csv"), ["ate_mean"], add_summary=True)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_psnr.csv"), ["psnr_mean"], add_summary=True)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_ssim.csv"), ["ssim_mean"], add_summary=True)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_lpips.csv"), ["lpips_mean"], add_summary=True)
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

    html = PAGE_TEMPLATE.format(
        ate_table=ate_table, psnr_table=psnr_table,
        ssim_table=ssim_table, lpips_table=lpips_table,
        count_table=count_table,
    )
    with open(REPORT_HTML, "w") as f:
        f.write(html)

    print(f"Wrote {REPORT_HTML}")
    print(f"Wrote {os.path.join(out_dir, 'table_ate_rmse.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_psnr.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_ssim.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_lpips.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_run_counts.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_ablation.csv')}")
    print(f"Wrote {ablation_txt_path}")
    print(f"Wrote {ablation_per_scene_txt_path}")
    print(f"Wrote {results_txt_path}")


if __name__ == "__main__":
    main()
