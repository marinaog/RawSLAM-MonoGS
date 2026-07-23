#!/usr/bin/env python3
"""Bar plot: ATE RMSE (cm), mean +/- std across runs, per scene, for three
configurations -- LDR baseline (srgb_l1), LDR improved (srgb_l1reinhard_logexp),
and HDR improved (raw_l1reinhard_logexp). Three bars per scene, one color each,
mean value annotated on top of each bar.

Usage:
    python scripts/generate_bar_plot.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
OUT_PNG = os.path.join(ROOT, "results", "ate_rmse_bar_plot.png")

# Chart tokens
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#0b0b0b" #52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS_LINE = "#c3c2b7"

CONFIGS = [
    ("srgb_l1", "LDR baseline", "#FF9999"),
    ("srgb_l1reinhard_logexp", "LDR + our pipeline", "#FF4D4D"),
    ("raw_l1reinhard_logexp", "HDR + our pipeline", "#3584e4"),
]


def scene_stats(df, base_config):
    sub = df[df.base_config == base_config]
    stats = sub.groupby("scene")["ate_rmse"].agg(["mean", "std", "count"])
    stats[["mean", "std"]] *= 100.0  # m -> cm
    return stats


def main():
    df = pd.read_csv(RESULTS_CSV)

    per_config_stats = {base_config: scene_stats(df, base_config) for base_config, _, _ in CONFIGS}

    scenes = sorted(set.intersection(*[set(s.index) for s in per_config_stats.values()]))

    x = np.arange(len(scenes))
    n = len(CONFIGS)
    group_width = 0.55  # narrower group -> bars within a scene sit close, groups sit further apart
    width = group_width / n

    fig, ax = plt.subplots(figsize=(max(10, len(scenes) * 1.6), 6.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for i, (base_config, label, color) in enumerate(CONFIGS):
        stats = per_config_stats[base_config].reindex(scenes)
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(
            x + offset, stats["mean"], width=width * 0.95,
            yerr=stats["std"], capsize=3,
            color=color, edgecolor=SURFACE, linewidth=1.0,
            error_kw=dict(ecolor=INK_SECONDARY, elinewidth=1.2),
            label=label, zorder=3,
        )
        for bar, mean in zip(bars, stats["mean"]):
            ax.annotate(
                f"{mean:.1f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, color=INK_PRIMARY, zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE, edgecolor="none", alpha=0.85),
            )

    ax.set_xticks(x)
    ax.set_xticklabels(scenes, rotation=30, ha="right", color=INK_PRIMARY, fontsize=10)
    ax.set_ylabel("ATE RMSE (cm)  —  lower is better", color=INK_SECONDARY, fontsize=11)
    ax.grid(True, axis="y", color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(AXIS_LINE)
    ax.tick_params(colors=INK_MUTED, labelsize=9)

    fig.suptitle("ATE RMSE (cm) per scene: LDR baseline vs. LDR improved vs. HDR improved\n(mean ± std across runs)",
                  color=INK_PRIMARY, fontsize=13, fontweight="bold", y=1.06)

    legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(CONFIGS), borderaxespad=0,
                        frameon=True, fontsize=9, labelcolor=INK_SECONDARY)
    legend.get_frame().set_facecolor(SURFACE)
    legend.get_frame().set_edgecolor(GRIDLINE)

    fig.tight_layout()
    fig.savefig(OUT_PNG, facecolor=SURFACE, bbox_inches="tight")
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
