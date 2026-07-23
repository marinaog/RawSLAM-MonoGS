#!/usr/bin/env python3
"""Plot PSNR (y) vs. ATE RMSE (x) -- mean +/- std across scenes -- for a fixed
shortlist of configurations per color space (vanilla/baseline, logexp +
no-ssim, logexp + ssim, logexp + no-ssim + max-grad-weight, logexp + ssim +
max-grad-weight), split into two panels: LDR (sRGB color space, first) and
HDR (raw color space, second). None of these use the perceptual-transform
loss. Configs are relabeled to match generate_ablation_plot.py's A..D /
A'..D' scheme (see DISPLAY_LABEL below), with in-between configs getting the
next free letters instead of reusing B/C.

Config membership and per-scene aggregation reuse
generate_config_report.py's CONFIG_DESC/build_masks, so the plot always
matches results/table_ate_rmse.csv and results/table_psnr.csv.

Usage:
    python scripts/generate_plot.py
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_config_report import CONFIG_DESC, build_masks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
OUT_PNG = os.path.join(ROOT, "results", "psnr_vs_ate_rmse.png")

# Chart tokens
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"

# HDR (raw): vanilla, logexp+no-ssim, logexp+no-ssim+max-grad, logexp+ssim+max-grad.
# (S -- raw l1_reinhard+logexp+ssim, no grad-weight -- has no runs yet, so
# it's left out here; add it back in once that combination has been run.)
HDR_KEYS = ["A", "D", "F", "R"]

# LDR (sRGB): baseline, l1_reinhard+logexp+no-ssim, l1_reinhard+logexp+ssim,
# l1_reinhard+logexp+no-ssim+max-grad, l1_reinhard+logexp+ssim+max-grad.
# P/Q set use_ssim=False explicitly ("no-ssim"); N/O leave use_ssim
# unspecified, which defaults to True for sRGB ("ssim").
LDR_KEYS = ["K", "N", "P", "Q", "O"]

# The plain-l1/no-logexp run in each color space is the reference the other
# variants build on -- shown with a dashed error bar to set it apart.
BASELINES = {"A", "K"}

# Display letters, matching generate_ablation_plot.py's A..D / A'..D' scheme:
# first = baseline/vanilla, last = the fullest LDR/HDR combo, and the
# in-between configs get the next free letters (E/F/G for LDR, E'/F' for HDR)
# instead of reusing B/C, since those already name different configs there.
DISPLAY_LABEL = {
    "K": "A", "P": "E", "N": "D", "Q": "G", "O": "F",
    "A": "A'", "D": "D'", "F": "F'", "R": "E'",
}

# Description text shown in the legend. The endpoints reuse
# generate_ablation_plot.py's exact wording; the rest fall back to an
# auto-generated summary of their CONFIG_DESC fields.
DISPLAY_DESC_OVERRIDE = {
    "K": "LDR baseline",
    "O": "LDR + logexp + L-Reinhard + grad-weight",
    "A": "HDR vanilla",
    "D": "HDR + logexp + L-Reinhard",
    "F": "HDR + logexp + L-Reinhard + grad-weight",
}


def config_label(key):
    if key in DISPLAY_DESC_OVERRIDE:
        desc = DISPLAY_DESC_OVERRIDE[key]
    else:
        _, loss, use_logexp, perc, ssim, gw = CONFIG_DESC[key]
        loss_label = "l1" if loss == "l1" else "l1+reinhard"
        logexp_label = "color-mlp" if use_logexp == "mlp" else ("logexp" if use_logexp else "no-logexp")
        bits = [loss_label, logexp_label]
        if perc.strip() == "perc +":
            bits.append("perceptual")
        if ssim.strip() == "ssim +":
            bits.append("ssim")
        elif ssim.strip() == "ssim -":
            bits.append("no-ssim")
        if gw.strip() == "gw max":
            bits.append("grad-weight")
        desc = " + ".join(bits)
    return f"{DISPLAY_LABEL[key]} — {desc}"


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, round(c))) for c in rgb))


def gradient_colors(start_hex, end_hex, n):
    """n evenly spaced colors (linear RGB) from start_hex to end_hex, so the
    first/last keys land exactly on the requested endpoint colors."""
    start, end = _hex_to_rgb(start_hex), _hex_to_rgb(end_hex)
    if n == 1:
        return [start_hex]
    return [
        _rgb_to_hex(tuple(s + (i / (n - 1)) * (e - s) for s, e in zip(start, end)))
        for i in range(n)
    ]


# Colors are keyed by *display letter* (not plotting order), so a relabel
# above doesn't silently reshuffle who gets which color.
# LDR: A/D pinned to the requested pink/maroon; E/F/G (the in-between
# configs) get their own orange ramp instead, so they read as a distinct
# group rather than more shades of the same red.
LDR_LETTER_COLORS = {"A": "#FF9999", "D": "#590000", "E": "green", "F": "orange", "G": "purple"}
#LDR_LETTER_COLORS.update(zip(["E", "F", "G"], gradient_colors("#FFCC80", "#B35900", 3)))

# HDR: A'/D' pinned to the requested blue/navy; E'/F' get their own orange
# ramp, mirroring the LDR treatment above.
HDR_LETTER_COLORS = {"A'": "#89A4EB", "D'": "#10345f", "E'": "green", "F'": "orange"}
#HDR_LETTER_COLORS.update(zip(["E'", "F'"], gradient_colors("#FFCC80", "#B35900", 2)))

LDR_COLORS = {key: LDR_LETTER_COLORS[DISPLAY_LABEL[key]] for key in LDR_KEYS}
HDR_COLORS = {key: HDR_LETTER_COLORS[DISPLAY_LABEL[key]] for key in HDR_KEYS}
COLORS = {**HDR_COLORS, **LDR_COLORS}


def scene_aggregate(sub):
    if len(sub) == 0:
        return None
    per_scene_ate = sub.groupby("scene")["ate_rmse"].mean().dropna()
    per_scene_psnr = sub.groupby("scene")["psnr"].mean().dropna()
    if len(per_scene_ate) == 0 or len(per_scene_psnr) == 0:
        return None
    return {
        "ate_mean": per_scene_ate.mean(), "ate_std": per_scene_ate.std(),
        "psnr_mean": per_scene_psnr.mean(), "psnr_std": per_scene_psnr.std(),
        "n_scenes": len(per_scene_ate), "n_runs": len(sub),
    }


def compute_points(df):
    masks = build_masks(df)
    return {key: scene_aggregate(df[mask]) for key, mask in masks.items()}


# Every label sits up-and-to-the-left of its point.
LABEL_OFFSET = (11, 11)


def plot_panel(ax, points, keys, title):
    ax.set_facecolor(SURFACE)
    handles = []
    for key in keys:
        p = points[key]
        if p is None:
            continue
        color = COLORS[key]
        marker = "^" if key in HDR_KEYS else "o"
        has_err = p["n_scenes"] > 1

        _, _, barlinecols = ax.errorbar(
            p["ate_mean"], p["psnr_mean"],
            xerr=p["ate_std"] if has_err else None,
            yerr=p["psnr_std"] if has_err else None,
            fmt=marker, color=color, ecolor=color, elinewidth=1.5, capsize=4,
            markersize=10, markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=3,
        )
        if key in BASELINES:
            for b in barlinecols:
                b.set_linestyle((0, (5, 3)))

        dx, dy = LABEL_OFFSET
        ax.annotate(
            DISPLAY_LABEL[key], (p["ate_mean"], p["psnr_mean"]), xytext=(dx, dy),
            textcoords="offset points", fontsize=10, fontweight="bold",
            color=INK_PRIMARY, ha="center", va="center", zorder=4,
            bbox=dict(boxstyle="round,pad=0.1", facecolor=SURFACE, edgecolor="none", alpha=0.75),
        )
        handles.append(Line2D(
            [0], [0], marker=marker, linestyle="none",
            markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.2,
            markersize=8, label=config_label(key),
        ))

    ax.set_xlabel("ATE RMSE (m)  —  lower is better", color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel("PSNR (dB)  —  higher is better", color=INK_SECONDARY, fontsize=11)
    ax.set_title(title, color=INK_PRIMARY, fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(AXIS_LINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9)

    legend = ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=9, labelcolor=INK_SECONDARY)
    legend.get_frame().set_facecolor(SURFACE)
    legend.get_frame().set_edgecolor(GRIDLINE)


def main():
    df = pd.read_csv(RESULTS_CSV)
    points = compute_points(df)

    for key in HDR_KEYS + LDR_KEYS:
        p = points[key]
        if p is None:
            print(f"{key}: no runs")
        else:
            print(f"{key}: ATE {p['ate_mean']:.4f} PSNR {p['psnr_mean']:.4f}  "
                  f"[n={p['n_runs']} runs / {p['n_scenes']} scenes]")

    fig, (ax_ldr, ax_hdr) = plt.subplots(2, 1, figsize=(6, 13), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    plot_panel(ax_ldr, points, LDR_KEYS, "LDR configurations (sRGB)")
    plot_panel(ax_hdr, points, HDR_KEYS, "HDR configurations (raw)")
    fig.suptitle(
        "PSNR vs. ATE RMSE across all configurations (mean +- std)",
        color=INK_PRIMARY, fontsize=14, fontweight="bold", y=0.995,
    )
    fig.tight_layout()
    fig.savefig(OUT_PNG, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
