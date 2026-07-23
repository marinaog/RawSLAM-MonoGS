#!/usr/bin/env python3
"""Plot PSNR (y) vs. ATE RMSE (x) & SSIM (x) vs LPIPS (y) -- split into a 1x2 layout.
Features high-visibility flow arrows that shrink before reaching the nodes to prevent overlap.

Usage:
    python scripts/generate_plot.py
"""

import os
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
OUT_PNG_psnrvsate = os.path.join(ROOT, "results", "ablation_psnr_vs_ate_rmse.png")
OUT_PNG_ssimvslpips = os.path.join(ROOT, "results", "ablation_ssim_vs_lpips.png")

# Chart tokens
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"

# High contrast palettes
SLOTS = {
    # Pinkish/Red series
    "A": "#FF9999",  # Soft Light Coral Pink
    "B": "#FF4D4D",  # Bright Red-Pink
    "C": "#E01B24",  # Dark Crimson Red
    "D": "#590000",  # Deepest Maroon
    "E": "orange",

    # Blueish series
    "A'": "#89A4EB",
    "B'": "#3584e4",
    "C'": "#2561a9",
    "D'": "#10345f",
    "E'": "orange"
}

LABELS = {
    "A": "baseline",
    "B": "log. param",
    "C": "L1-Reinhard",
    "D": "log. param. + L11-Reinhard",
    "E": "log. param + L-Reinhard + grad-weighted",
    "A'": "vanilla",
    "B'": "log. param",
    "C'": "L1-Reinhard",
    "D'": "log. param + L1-Reinhard",
    "E'": "log. param + L-Reinhard + L-SSIM + grad-weighted",
}

IS_HDR = {"A": False, "B": False, "C": False, "D": False, "E": False, "A'": True, "B'": True, "C'": True, "D'": True, "E'": True}
DISCONTINUED = {"A", "A'"}

# Directed flow definitions
FLOWS_LDR = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("D", "E")]
FLOWS_HDR = [("A'", "B'"), ("A'", "C'"), ("B'", "D'"), ("C'", "D'"), ("D'", "E'")]

# Manual label offsets (points), one dict per metric pair -- a single fixed
# (-8, 8) offset for every point caused real overlaps (C/D collide in both
# LDR panels, B'/D' collide in the HDR SSIM/LPIPS panel) since points land in
# very different relative positions depending on which two metrics are
# plotted, and some flow arrows crossed straight through a label (e.g.
# A'->C' in the ATE/PSNR HDR panel). Verified collision-free (label vs.
# marker, label vs. label, and label vs. arrow line, using each panel's
# actual rendered bounding boxes, error bars included) against the current
# results.csv.
LABEL_OFFSETS_ATE = {
    "A": (11, 11), "B": (11, -11), "C": (-11, 11), "D": (11, -11),  "E": (-11, 11),
    "A'": (11, -11), "B'": (11, -11), "C'": (11, 11), "D'": (11, 11), "E'": (-11, 11),
}
LABEL_OFFSETS_SSIM = {
    "A": (-12, 0), "B": (-12, 0), "C": (12, 0), "D": (0, -16),  "E": (0, 16),
    "A'": (0, -16), "B'": (-16, 0), "C'": (0, 16), "D'": (0, -16), "E'": (-16, 0),
}


def scene_aggregate(df, mask):
    sub = df[mask]
    if len(sub) == 0:
        return {k: None for k in ["ate_mean", "ate_std", "psnr_mean", "psnr_std", "ssim_mean", "ssim_std", "lpips_mean", "lpips_std"]}
    per_scene_ate = sub.groupby("scene")["ate_rmse"].mean()
    per_scene_psnr = sub.groupby("scene")["psnr"].mean()
    per_scene_ssim = sub.groupby("scene")["ssim"].mean()
    per_scene_lpips = sub.groupby("scene")["lpips"].mean()
    return {
        "ate_mean": per_scene_ate.mean(), "ate_std": per_scene_ate.std(),
        "psnr_mean": per_scene_psnr.mean(), "psnr_std": per_scene_psnr.std(),
        "ssim_mean": per_scene_ssim.mean(), "ssim_std": per_scene_ssim.std(),
        "lpips_mean": per_scene_lpips.mean(), "lpips_std": per_scene_lpips.std(),
    }


def compute_points(df):
    points = {}
    # LDR
    points["A"] = scene_aggregate(df, df.base_config == "baseline_srgb_l1_ssimTrue")
    points["B"] = scene_aggregate(df, (df.color_space == "srgb") & (df.loss.isna() | (df.loss == "l1")) & (df.use_logexp == True))
    points["C"] = scene_aggregate(df, (df.color_space == "srgb") & (df.loss == "l1_reinhard") & (df.use_logexp == False) & (df.use_ssim_specified == False) & (df.use_grad_weight == False))
    points["D"] = scene_aggregate(df, (df.color_space == "srgb") & (df.loss == "l1_reinhard") & (df.use_logexp == True) & (df.use_ssim_specified == False) & (df.use_grad_weight == False))
    points["E"] = scene_aggregate(df, (df.color_space == "srgb") & (df.loss == "l1_reinhard") & (df.use_logexp == True) & (df.use_ssim_specified == False) & (df.use_grad_weight == True))

    # HDR Constant Reference for A'
    points["A'"] = {
        "ate_mean": 0.51, "ate_std": 0.16459, "psnr_mean": 17.553566, "psnr_std": 1.473179,
        "ssim_mean": 0.5845976813, "ssim_std": 0.05587295719, "lpips_mean": 0.5580471404, "lpips_std": 0.06258382696,
    }
    points["B'"] = scene_aggregate(df, (df.color_space == "raw") & (df.loss.isna() | (df.loss == "l1")) & (df.use_logexp == True))
    points["C'"] = scene_aggregate(df, (df.color_space == "raw") & (df.loss == "l1_reinhard") & (df.use_logexp == False) & (df.use_perceptual_transform == False) & (df.use_ssim_specified == False) & (df.use_grad_weight == False))
    points["D'"] = scene_aggregate(df, (df.color_space == "raw") & (df.loss == "l1_reinhard") & (df.use_logexp == True) & (df.use_perceptual_transform == False) & (df.use_ssim == False) & (df.use_grad_weight == False))
    points["E'"] = scene_aggregate(df, (df.color_space == "raw") & (df.loss == "l1_reinhard") & (df.use_logexp == True) & (df.use_perceptual_transform == False) & (df.use_ssim == True) & (df.use_grad_weight == True))
    
    return points


def setup_subplot_axes(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=11)
    ax.set_title(title, color=INK_PRIMARY, fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]: ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]: ax.spines[spine].set_color(AXIS_LINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9)


def draw_arrows(ax, points, flows, x_key, y_key, color):
    for src, dst in flows:
        p_src, p_dst = points[src], points[dst]
        if p_src[x_key] is None or p_dst[x_key] is None: continue
        
        # shrinkA and shrinkB pull the arrow tips back away from the exact center coordinates 
        # so they elegantly sit completely on top and outside of the shapes
        ax.annotate(
            "", 
            xy=(p_dst[x_key], p_dst[y_key]), 
            xytext=(p_src[x_key], p_src[y_key]),
            arrowprops=dict(
                arrowstyle="-|>", 
                color=color, 
                lw=2.0, 
                mutation_scale=15, 
                shrinkA=10, 
                shrinkB=10, 
                zorder=5
            )
        )


def plot_geometry(points, x_key, y_key, xlabel, ylabel, title, out_path, label_offsets):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    setup_subplot_axes(ax1, "LDR Configurations", xlabel, ylabel)
    setup_subplot_axes(ax2, "HDR Configurations", xlabel, ylabel)

    ldr_keys, hdr_keys = ["A", "B", "C", "D", "E"], ["A'", "B'", "C'", "D'", "E'"]

    # Render Scatter Points and Error Bars
    for ax, keys in zip([ax1, ax2], [ldr_keys, hdr_keys]):
        for key in keys:
            p = points[key]
            if p[x_key] is None: continue
            color = SLOTS[key]
            marker = "^" if IS_HDR[key] else "o"

            _, _, barlinecols = ax.errorbar(
                p[x_key], p[y_key], xerr=p[x_key.replace("_mean", "_std")], yerr=p[y_key.replace("_mean", "_std")],
                fmt=marker, color=color, ecolor=color, elinewidth=1.5, capsize=4,
                markersize=11, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=2
            )
            if key in DISCONTINUED:
                for b in barlinecols: b.set_linestyle((0, (5, 3)))

            # Label offset tuned per key/panel to avoid collisions (see LABEL_OFFSETS_*)
            dx, dy = label_offsets[key]
            ax.annotate(
                key, (p[x_key], p[y_key]), xytext=(dx, dy),
                textcoords="offset points", fontsize=12, fontweight="bold",
                color=INK_PRIMARY, ha="center", va="center", zorder=4
            )

        # Standard Legend Generation
        legend_title = "HDR" if ax is ax2 else "LDR"
        title_handle = Line2D([0], [0], color="none", label=legend_title)
        handles = [title_handle] + [
            Line2D([0], [0], marker="^" if IS_HDR[k] else "o", linestyle="none",
                   markerfacecolor=SLOTS[k], markeredgecolor=SURFACE, markeredgewidth=1.2,
                   markersize=9, label=f"{k}: {LABELS[k]}")
            for k in keys if points[k][x_key] is not None
        ]
        legend = ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=7, labelcolor=INK_SECONDARY)
        legend.get_texts()[0].set_fontweight("bold")
        legend.get_texts()[0].set_color(INK_PRIMARY)
        legend.get_texts()[0].set_fontsize(8)
        legend.get_frame().set_facecolor(SURFACE)
        legend.get_frame().set_edgecolor(GRIDLINE)

    # Render Flow Lines clearly on top of points with boundaries respected
#    draw_arrows(ax1, points, FLOWS_LDR, x_key, y_key, color="dodgerblue")
#    draw_arrows(ax2, points, FLOWS_HDR, x_key, y_key, color="orangered")

    fig.suptitle(title, color=INK_PRIMARY, fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {out_path}")


def main():
    df = pd.read_csv(RESULTS_CSV)
    points = compute_points(df)
    
    # Generate Plots
    plot_geometry(points, "ate_mean", "psnr_mean", "ATE RMSE (m)  —  lower is better", "PSNR (dB)  —  higher is better",
                  "PSNR vs. ATE RMSE (m) for configurations (mean +- std across scenes)", OUT_PNG_psnrvsate, LABEL_OFFSETS_ATE)
    plot_geometry(points, "ssim_mean", "lpips_mean", "SSIM  —  higher is better", "LPIPS  —  lower is better",
                  "LPIPS vs. SSIM for configurations\n(mean +- std across scenes)", OUT_PNG_ssimvslpips, LABEL_OFFSETS_SSIM)


if __name__ == "__main__":
    main()