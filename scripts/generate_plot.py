#!/usr/bin/env python3
"""Plot PSNR (y) vs. ATE RMSE (x) -- mean +/- std across the 10 scenes -- for
five reference/loss configurations:

    A  LDR baseline                        srgb, l1, no logexp, no grad-weight, ssim on
    B  HDR vanilla                         raw,  l1, no logexp        (reference value; not in results.csv)
    C  LDR + logexp + L-Reinhard (ssim)    srgb, l1_reinhard, logexp, ssim implicit-true, no grad-weight
    D  HDR + logexp                        raw,  l1, logexp, no ssim/grad-weight/perceptual
    E  HDR + logexp + L-Reinhard           raw,  l1_reinhard, logexp, no ssim/grad-weight/perceptual

A, C, D, E are computed live from results/results.csv: mean of each scene's
mean, then mean/std across those 10 per-scene values (so repeated runs within
a scene don't outweigh a scene with fewer runs). B has no matching runs in
results.csv (predates this tracking), so its mean/std are a fixed external
reference value instead.

Usage:
    python scripts/generate_plot.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
OUT_PNG_psnrvsate = os.path.join(ROOT, "results", "psnr_vs_ate_rmse.png")
OUT_PNG_ssimvslpips = os.path.join(ROOT, "results", "ssim_vs_lpips.png")

# Chart tokens (dataviz skill reference palette: light chart surface + first
# five categorical slots, assigned in the palette's fixed order).
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"

SLOTS = {
    # Pinkish (Softer to Darker)
    "A": "#FA8072",  # Salmon (Softest)
    "B": "#F06C5E",  # Soft Coral
    "C": "#E85B4E",  # Medium Coral
    "D": "#E04A3F",  # Dark Pink / Red-Orange
    "E": "#C73328",  # Deepest Red-Pink

    # Blueish (Softer to Darker)
    "A'": "#76A5D9", # Soft Aqua
    "B'": "#2A9D8F", # Teal / Blue-Green
    "C'": "#1D7494", # Medium Blue
    "D'": "#004C8F", # Deep Blue
    "E'": "#003366"  # Deepest Navy
}

LABELS = {
    "A": "LDR baseline",
    "B": "LDR + logexp",
    "C": "LDR + L-Reinhard",
    "D": "LDR + logexp + L-Reinhard",
    "A'": "HDR vanilla",
    "B'": "HDR + logexp",
    "C'": "HDR + L-Reinhard",
    "D'": "HDR + logexp + L-Reinhard",
}

# HDR configs get a triangle marker, LDR configs keep the circle.
IS_HDR = {"A": False, "B": False, "C": False, "D": False, "E": False, "A'": True, "B'": True, "C'": True, "D'": True, "E'": True}

# Baseline/vanilla configs are shown with a dashed error bar to set them
# apart as the (discontinued) reference points the others are compared to.
DISCONTINUED = {"A", "A'"}

# Manual label offsets (points), one dict per plot since the two plots put
# these configs in very different relative positions -- e.g. C/D are close in
# ATE/PSNR but nearly coincide in SSIM/LPIPS, and B'/D' nearly coincide only
# in SSIM/LPIPS. Verified collision-free (label vs. marker and label vs.
# label, using each plot's actual rendered bounding boxes, error bars
# included) against the current results.csv.
LABEL_OFFSETS_ATE = {
    "A": (-12, 0),
    "B": (-12, 0),
    "C": (12, 0),
    "D": (-12, 0),
    "A'": (0, -16),
    "B'": (0, -16),
    "C'": (0, -16),
    "D'": (0, -16),
}
LABEL_OFFSETS_SSIM = {
    "A": (-12, 0),
    "B": (-12, 0),
    "C": (12, 0),
    "D": (0, -16),
    "A'": (0, -16),
    "B'": (0, 16),
    "C'": (0, -16),
    "D'": (0, -16),
}


def scene_aggregate(df, mask):
    sub = df[mask]
    per_scene_ate = sub.groupby("scene")["ate_rmse"].mean()
    per_scene_psnr = sub.groupby("scene")["psnr"].mean()
    per_scene_ssim = sub.groupby("scene")["ssim"].mean()
    per_scene_lpips = sub.groupby("scene")["lpips"].mean()
    return {
        "ate_mean": per_scene_ate.mean(),
        "ate_std": per_scene_ate.std(),
        "psnr_mean": per_scene_psnr.mean(),
        "psnr_std": per_scene_psnr.std(),
        "ssim_mean": per_scene_ssim.mean(),
        "ssim_std": per_scene_ssim.std(),
        "lpips_mean": per_scene_lpips.mean(),
        "lpips_std": per_scene_lpips.std(),
        "n_scenes": len(per_scene_ate),
        "n_runs": len(sub),
    }


def compute_points(df):
    points = {}

    # LDR
    points["A"] = scene_aggregate(df, df.base_config == "baseline_srgb_l1_ssimTrue")
    points["B"] = scene_aggregate(
        df,
        (df.color_space == "srgb") & (df.loss.isna() | (df.loss == "l1")) & (df.use_logexp == True)
        & (df.use_ssim_specified == False) & (df.use_grad_weight == False))
    points["C"] = scene_aggregate(
        df,
        (df.color_space == "srgb") & (df.loss == "l1_reinhard") & (df.use_logexp == False)  
        & (df.use_ssim_specified == False) & (df.use_grad_weight == False))
    points["D"] = scene_aggregate(
        df,
        (df.color_space == "srgb") & (df.loss == "l1_reinhard") & (df.use_logexp == True)  
        & (df.use_ssim_specified == False) & (df.use_grad_weight == False))

    # HDR
    points["A'"] = {
        "ate_mean": 0.51, "ate_std": 0.16459,
        "psnr_mean": 17.553566, "psnr_std": 1.473179,
        "ssim_mean": 0.5845976813, "ssim_std": 0.05587295719,
        "lpips_mean": 0.5580471404, "lpips_std": 0.06258382696,
        "n_scenes": 8, "n_runs": 24,
    }
    points["B'"] = scene_aggregate(
        df,
        (df.color_space == "raw") & (df.loss.isna() | (df.loss == "l1")) & (df.use_logexp == True))
    points["C'"] = scene_aggregate(
        df,
        (df.color_space == "raw") & (df.loss == "l1_reinhard") & (df.use_logexp == False)  
        & (df.use_perceptual_transform == False) & (df.use_ssim_specified == False) & (df.use_grad_weight == False))
    points["D'"] = scene_aggregate(
        df,
        (df.color_space == "raw") & (df.loss == "l1_reinhard") & (df.use_logexp == True)  # noqa: E712
        & (df.use_perceptual_transform == False) & (df.use_ssim == False) & (df.use_grad_weight == False),  # noqa: E712
    )

    return points


def plot_atevspsnr(points):
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    markers = {}
    for key in ["A", "B", "C", "D", "A'", "B'", "C'", "D'"]:
        p = points[key]
        color = SLOTS[key]
        has_err = p["ate_std"] is not None
        marker = "^" if IS_HDR[key] else "o"
        markers[key] = marker
        xerr = p["ate_std"] if has_err else None
        yerr = p["psnr_std"] if has_err else None

        _, _, barlinecols = ax.errorbar(
            p["ate_mean"], p["psnr_mean"], xerr=xerr, yerr=yerr,
            fmt=marker, color=color, ecolor=color, elinewidth=1.5, capsize=4,
            markersize=11, markeredgecolor=SURFACE, markeredgewidth=1.5,
            zorder=3,
        )
        if key in DISCONTINUED:
            for barlinecol in barlinecols:
                barlinecol.set_linestyle((0, (5, 3)))
        dx, dy = LABEL_OFFSETS_ATE[key]
        ax.annotate(
            key, (p["ate_mean"], p["psnr_mean"]), xytext=(dx, dy),
            textcoords="offset points", fontsize=12, fontweight="bold",
            color=INK_PRIMARY, ha="center", va="center",
        )

    ax.set_xlabel("ATE RMSE (m)  —  lower is better", color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel("PSNR (dB)  —  higher is better", color=INK_SECONDARY, fontsize=11)
    ax.set_title(
        "PSNR vs. ATE RMSE across configurations\nmean ± std across scenes",
        color=INK_PRIMARY, fontsize=13, fontweight="bold", pad=14,
    )

    ax.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(AXIS_LINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9)

    handles = [
        Line2D(
            [0], [0], marker=markers[key], linestyle="none",
            markerfacecolor=SLOTS[key], markeredgecolor=SURFACE, markeredgewidth=1.2,
            markersize=9, label=f"{key} — {LABELS[key]}",
        )
        for key in ["A", "B", "C", "D", "A'", "B'", "C'", "D'"]
    ]
    legend = ax.legend(
        handles=handles, loc="upper right", frameon=True, fontsize=9,
        labelcolor=INK_SECONDARY, handletextpad=0.6, borderpad=0.7,
    )
    legend.get_frame().set_facecolor(SURFACE)
    legend.get_frame().set_edgecolor(GRIDLINE)
    legend.get_frame().set_linewidth(1)

    fig.tight_layout()
    fig.savefig(OUT_PNG_psnrvsate, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {OUT_PNG_psnrvsate}")

def plot_ssimvslpips(points):
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    markers = {}
    for key in ["A", "B", "C", "D", "A'", "B'", "C'", "D'"]:
        p = points[key]
        color = SLOTS[key]
        has_err = p["ssim_std"] is not None
        marker = "^" if IS_HDR[key] else "o"
        markers[key] = marker
        xerr = p["ssim_std"] if has_err else None
        yerr = p["lpips_std"] if has_err else None

        _, _, barlinecols = ax.errorbar(
            p["ssim_mean"], p["lpips_mean"], xerr=xerr, yerr=yerr,
            fmt=marker, color=color, ecolor=color, elinewidth=1.5, capsize=4,
            markersize=11, markeredgecolor=SURFACE, markeredgewidth=1.5,
            zorder=3,
        )
        if key in DISCONTINUED:
            for barlinecol in barlinecols:
                barlinecol.set_linestyle((0, (5, 3)))
        dx, dy = LABEL_OFFSETS_SSIM[key]
        ax.annotate(
            key, (p["ssim_mean"], p["lpips_mean"]), xytext=(dx, dy),
            textcoords="offset points", fontsize=12, fontweight="bold",
            color=INK_PRIMARY, ha="center", va="center",
        )

    ax.set_xlabel("SSIM  —  higher is better", color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel("LPIPS  —  lower is better", color=INK_SECONDARY, fontsize=11)
    ax.set_title(
        "LPIPS vs. SSIM across loss configurations\nmean ± std across scenes",
        color=INK_PRIMARY, fontsize=13, fontweight="bold", pad=14,
    )

    ax.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(AXIS_LINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9)

    handles = [
        Line2D(
            [0], [0], marker=markers[key], linestyle="none",
            markerfacecolor=SLOTS[key], markeredgecolor=SURFACE, markeredgewidth=1.2,
            markersize=9, label=f"{key} — {LABELS[key]}",
        )
        for key in ["A", "B", "C", "D", "A'", "B'", "C'", "D'"]
    ]
    legend = ax.legend(
        handles=handles, loc="upper right", frameon=True, fontsize=9,
        labelcolor=INK_SECONDARY, handletextpad=0.6, borderpad=0.7,
    )
    legend.get_frame().set_facecolor(SURFACE)
    legend.get_frame().set_edgecolor(GRIDLINE)
    legend.get_frame().set_linewidth(1)

    fig.tight_layout()
    fig.savefig(OUT_PNG_ssimvslpips, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {OUT_PNG_ssimvslpips}")

def main():
    df = pd.read_csv(RESULTS_CSV)
    points = compute_points(df)
    for key in ["A", "B", "C", "D", "A'", "B'", "C'", "D'"]:
        p = points[key]
        n_note = f"n={p['n_runs']} runs / {p['n_scenes']} scenes" if p["n_runs"] is not None else "reference value, no run data"
        print(f"{key} ({LABELS[key]}): ATE {p['ate_mean']:.4f} PSNR {p['psnr_mean']:.4f}  [{n_note}]")
    plot_atevspsnr(points)
    plot_ssimvslpips(points)


if __name__ == "__main__":
    main()
