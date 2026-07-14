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
OUT_PNG = os.path.join(ROOT, "results", "psnr_vs_ate_rmse.png")

# Chart tokens (dataviz skill reference palette: light chart surface + first
# five categorical slots, assigned in the palette's fixed order).
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"

SLOTS = {
    "A": "#FA8072", #"#FA8072", # salmon
    "B": "#76A5D9", #"#1baf7a",  # aqua
    "C": "#E04A3F", #"#008300",  # green
    "D": "#2A9D8F", #"#2a78d6",  # blue
    "E": "#004C8F", #"#4a3aa7",  # violet
}

LABELS = {
    "A": "LDR baseline",
    "B": "HDR vanilla",
    "C": "LDR + logexp + L-Reinhard (ssim)",
    "D": "HDR + logexp",
    "E": "HDR + logexp + L-Reinhard",
}

# Manual label offsets (points) so the 5 direct labels don't collide -- tuned
# by eye against this dataset's actual layout (C and E sit close in x).
LABEL_OFFSETS = {
    "A": (10, 8),
    "B": (10, -14),
    "C": (10, 8),
    "D": (-14, -16),
    "E": (10, -16),
}


def scene_aggregate(df, mask):
    sub = df[mask]
    per_scene_ate = sub.groupby("scene")["ate_rmse"].mean()
    per_scene_psnr = sub.groupby("scene")["psnr"].mean()
    return {
        "ate_mean": per_scene_ate.mean(),
        "ate_std": per_scene_ate.std(),
        "psnr_mean": per_scene_psnr.mean(),
        "psnr_std": per_scene_psnr.std(),
        "n_scenes": len(per_scene_ate),
        "n_runs": len(sub),
    }


def compute_points(df):
    points = {}

    points["A"] = scene_aggregate(df, df.base_config == "baseline_srgb_l1_ssimTrue")

    points["B"] = {
        "ate_mean": 0.51, "ate_std": 0.16459,
        "psnr_mean": 17.553566, "psnr_std": 1.473179,
        "n_scenes": None, "n_runs": None,
    }

    points["C"] = scene_aggregate(
        df,
        (df.color_space == "srgb") & (df.loss == "l1_reinhard") & (df.use_logexp == True)  # noqa: E712
        & (df.use_ssim_specified == False) & (df.use_grad_weight == False),  # noqa: E712
    )

    points["D"] = scene_aggregate(
        df,
        (df.color_space == "raw") & (df.loss == "l1") & (df.use_logexp == True),  # noqa: E712
    )

    points["E"] = scene_aggregate(
        df,
        (df.color_space == "raw") & (df.loss == "l1_reinhard") & (df.use_logexp == True)  # noqa: E712
        & (df.use_perceptual_transform == False) & (df.use_ssim == False) & (df.use_grad_weight == False),  # noqa: E712
    )

    return points


def plot(points):
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    markers = {}
    for key in ["A", "B", "C", "D", "E"]:
        p = points[key]
        color = SLOTS[key]
        has_err = p["ate_std"] is not None
        marker = "o" if has_err else "D"
        markers[key] = marker
        xerr = p["ate_std"] if has_err else None
        yerr = p["psnr_std"] if has_err else None

        ax.errorbar(
            p["ate_mean"], p["psnr_mean"], xerr=xerr, yerr=yerr,
            fmt=marker, color=color, ecolor=color, elinewidth=1.5, capsize=4,
            markersize=11, markeredgecolor=SURFACE, markeredgewidth=1.5,
            zorder=3,
        )
        dx, dy = LABEL_OFFSETS[key]
        ax.annotate(
            key, (p["ate_mean"], p["psnr_mean"]), xytext=(dx, dy),
            textcoords="offset points", fontsize=12, fontweight="bold",
            color=INK_PRIMARY, ha="center", va="center",
        )

    ax.set_xlabel("ATE RMSE (m)  —  lower is better", color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel("PSNR (dB)  —  higher is better", color=INK_SECONDARY, fontsize=11)
    ax.set_title(
        "PSNR vs. ATE RMSE across loss configurations\nmean ± std across scenes",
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
        for key in ["A", "B", "C", "D", "E"]
    ]
    legend = ax.legend(
        handles=handles, loc="upper right", frameon=True, fontsize=9,
        labelcolor=INK_SECONDARY, handletextpad=0.6, borderpad=0.7,
    )
    legend.get_frame().set_facecolor(SURFACE)
    legend.get_frame().set_edgecolor(GRIDLINE)
    legend.get_frame().set_linewidth(1)

    fig.tight_layout()
    fig.savefig(OUT_PNG, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {OUT_PNG}")


def main():
    df = pd.read_csv(RESULTS_CSV)
    points = compute_points(df)
    for key in ["A", "B", "C", "D", "E"]:
        p = points[key]
        n_note = f"n={p['n_runs']} runs / {p['n_scenes']} scenes" if p["n_runs"] is not None else "reference value, no run data"
        print(f"{key} ({LABELS[key]}): ATE {p['ate_mean']:.4f} PSNR {p['psnr_mean']:.4f}  [{n_note}]")
    plot(points)


if __name__ == "__main__":
    main()
