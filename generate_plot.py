#!/usr/bin/env python3
"""Generate experiment result plots from SLAM result directories.

Saves to results/:
  ate_rmse_per_config.png   — ATE RMSE grouped by configuration
  ate_rmse_vs_psnr.png      — per-config mean ± std of ATE RMSE vs PSNR
  ssim_vs_lpips.png         — per-config mean ± std of SSIM vs LPIPS

Usage:
    python generate_plot.py
"""

import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from collections import defaultdict

RESULTS_ROOT = "results/datasets_rawslam"
OUT_DIR = "results"

SCENES = [
    "candles", "bottles", "boxes", "cabin", "christmas",
    "coat_rack", "coffee", "kitchen", "nerdy_robot", "small_city",
]

# ── Config key: (raw, perc, ssim, weight, logexp) ────────────────────────────
# Ordered for display: LDR logexp first, LDR no-logexp, HDR logexp, HDR no-logexp
CONFIGS = [
    # LDR with logexp
    (False, False, False, False, True),   # LDR ssimF, no weight
    (False, False, True,  False, True),   # LDR ssim=T, no weight
    (False, False, False, True,  True),   # LDR ssimF, weight
    # LDR without logexp
    (False, False, True,  False, False),  # LDR l1rh, no logexp
    # HDR with logexp
    (True,  False, False, False, True),   # HDR basic
    (True,  False, False, True,  True),   # HDR mgw
    (True,  True,  False, True,  True),   # HDR perc+mgw
    (True,  True,  True,  True,  True),   # HDR perc+mgw+ssim
    # HDR without logexp
    (True,  False, False, False, False),  # HDR l1rh, no logexp
]

CONFIG_LABELS = {
    (False, False, False, False, True):  "LDR\nl1rh ssim=F\nlogexp",
    (False, False, True,  False, True):  "LDR\nl1rh\nlogexp",
    (False, False, False, True,  True):  "LDR\nl1rh+mgw\nssim=F logexp",
    (False, False, True,  False, False): "LDR\nl1rh",
    (True,  False, False, False, True):  "HDR\nl1rh\nlogexp",
    (True,  False, False, True,  True):  "HDR\nl1rh+mgw\nlogexp",
    (True,  True,  False, True,  True):  "HDR\nl1rh_perc\n+mgw logexp",
    (True,  True,  True,  True,  True):  "HDR\nl1rh_perc\n+mgw+ssim logexp",
    (True,  False, False, False, False): "HDR\nl1rh",
}

CONFIG_LEGEND_LABELS = {
    (False, False, False, False, True):  "LDR l1rh ssim=F logexp",
    (False, False, True,  False, True):  "LDR l1rh logexp",
    (False, False, False, True,  True):  "LDR l1rh+mgw ssim=F logexp",
    (False, False, True,  False, False): "LDR l1rh (no logexp)",
    (True,  False, False, False, True):  "HDR l1rh logexp",
    (True,  False, False, True,  True):  "HDR l1rh+mgw logexp",
    (True,  True,  False, True,  True):  "HDR l1rh_perc+mgw logexp",
    (True,  True,  True,  True,  True):  "HDR l1rh_perc+mgw+ssim logexp",
    (True,  False, False, False, False): "HDR l1rh (no logexp)",
}

# Reference categorical palette (slots 1–8, CVD-validated)
# HDR no-logexp shares green with HDR basic logexp — shape distinguishes them
CONFIG_COLORS = {
    (False, False, False, False, True):  "#eda100",  # yellow   slot 3
    (False, False, True,  False, True):  "#2a78d6",  # blue     slot 1
    (False, False, False, True,  True):  "#eb6834",  # orange   slot 8
    (False, False, True,  False, False): "#1baf7a",  # aqua     slot 2
    (True,  False, False, False, True):  "#008300",  # green    slot 4
    (True,  False, False, True,  True):  "#4a3aa7",  # violet   slot 5
    (True,  True,  False, True,  True):  "#e34948",  # red      slot 6
    (True,  True,  True,  True,  True):  "#e87ba4",  # magenta  slot 7
    (True,  False, False, False, False): "#008300",  # green    slot 4 (diamond = no-logexp)
}

# Shape encoding: ○ = LDR (raw=False), △ = HDR (raw=True)
CONFIG_MARKERS = {k: ("^" if k[0] else "o") for k in CONFIGS}

# Hollow (no fill) for no-logexp entries so they're visually distinct
CONFIG_HOLLOW = {k: (not k[4]) for k in CONFIGS}

# Dashed error bars for the two "vanilla" baselines (no extra features beyond l1_reinhard)
DASHED_CONFIGS = {
    (False, False, True,  False, False),  # LDR baseline (no logexp)
    (True,  False, False, False, False),  # HDR vanilla  (no logexp)
}

# Chart chrome (reference palette)
SURFACE = "#fcfcfb"
GRID    = "#e1e0d9"
MUTED   = "#898781"
INK     = "#0b0b0b"
INK2    = "#52514e"

# Group boundaries for plot 1 (indices after which to draw a faint divider)
LDR_LOGEXP_END  = 2   # after index 2 (3 LDR-logexp configs)
LDR_END         = 3   # after index 3 (1 LDR-nologexp)
HDR_LOGEXP_END  = 7   # after index 7 (4 HDR-logexp configs)


# ── Data collection ───────────────────────────────────────────────────────────

def parse_config(path):
    """Return (raw, perc, ssim, weight, logexp) from a saved config.yml."""
    if not os.path.exists(path):
        return None
    raw = perc = ssim = weight = logexp = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("raw:"):
                raw = "true" in s.lower()
            elif s.startswith("use_perceptual_transform:"):
                perc = "true" in s.lower()
            elif s.startswith("use_ssim:"):
                ssim = "true" in s.lower()
            elif s.startswith("use_grad_weight:"):
                val = s.split(":", 1)[1].strip().strip("\"'").lower()
                weight = val not in ("false", "none", "")
            elif s.startswith("use_logexp:"):
                logexp = "true" in s.lower()
    if raw    is None: raw    = False
    if perc   is None: perc   = False
    if weight is None: weight = False
    if logexp is None: logexp = False
    if ssim   is None: ssim   = not raw  # backend default
    return (raw, perc, ssim, weight, logexp)


def collect_data():
    """Return {config_key: {scene: {ate, psnr, ssim_v, lpips}}} with averaged runs."""
    raw_data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for scene in SCENES:
        sp = os.path.join(RESULTS_ROOT, scene)
        if not os.path.isdir(sp):
            continue
        bases = [sp]
        ep = os.path.join(sp, "experiments")
        if os.path.isdir(ep):
            bases.append(ep)
        for base in bases:
            for rd in sorted(os.listdir(base)):
                run_path = os.path.join(base, rd)
                if not os.path.isdir(run_path):
                    continue
                ate_file  = os.path.join(run_path, "ate_rmse.txt")
                cfg_file  = os.path.join(run_path, "config.yml")
                psnr_file = os.path.join(run_path, "psnr", "after_opt", "final_result.json")
                if not os.path.isfile(ate_file):
                    continue
                key = parse_config(cfg_file)
                if key is None or key not in CONFIGS:
                    continue
                raw_data[key][scene]["ate"].append(float(open(ate_file).read().strip()))
                if os.path.isfile(psnr_file):
                    d = json.load(open(psnr_file))
                    raw_data[key][scene]["psnr"].append(d.get("mean_psnr"))
                    raw_data[key][scene]["ssim_v"].append(d.get("mean_ssim"))
                    raw_data[key][scene]["lpips"].append(d.get("mean_lpips"))

    avg = {}
    for key, scene_dict in raw_data.items():
        avg[key] = {}
        for scene, metrics in scene_dict.items():
            avg[key][scene] = {
                m: sum(v for v in vals if v is not None) / len([v for v in vals if v is not None])
                for m, vals in metrics.items()
                if any(v is not None for v in vals)
            }
    return avg


def config_stats(avg, key, metric_x, metric_y):
    """Return (xs, ys, mean_x, std_x, mean_y, std_y) across all scenes for a config."""
    sv = avg.get(key, {})
    xs = [sv[s][metric_x] for s in sv if metric_x in sv[s] and metric_y in sv[s]]
    ys = [sv[s][metric_y] for s in sv if metric_x in sv[s] and metric_y in sv[s]]
    if not xs:
        return [], [], None, None, None, None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = math.sqrt(sum((x - mx)**2 for x in xs) / n) if n > 1 else 0.0
    sy = math.sqrt(sum((y - my)**2 for y in ys) / n) if n > 1 else 0.0
    return xs, ys, mx, sx, my, sy


# ── Plot helpers ──────────────────────────────────────────────────────────────

def apply_style(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def scatter_kwargs(key, size=72):
    color  = CONFIG_COLORS[key]
    marker = CONFIG_MARKERS[key]
    hollow = CONFIG_HOLLOW[key]
    return dict(
        color=color if not hollow else "none",
        markerfacecolor="none" if hollow else color,
        markeredgecolor=color,
        marker=marker,
        s=size,
        zorder=3,
        linewidths=1.2 if hollow else 0.8,
        edgecolors=color,
    )


def legend_handle(key):
    color  = CONFIG_COLORS[key]
    marker = CONFIG_MARKERS[key]
    hollow = CONFIG_HOLLOW[key]
    return mlines.Line2D(
        [], [],
        color=color,
        marker=marker,
        linestyle="none",
        markersize=7,
        markerfacecolor="none" if hollow else color,
        markeredgecolor=color,
        markeredgewidth=1.2 if hollow else 0.6,
        label=CONFIG_LEGEND_LABELS[key],
    )


def config_legend_handles():
    return [legend_handle(k) for k in CONFIGS]


# ── Plot 1: ATE RMSE grouped by config ───────────────────────────────────────

def plot_ate_per_config(avg):
    n_cfg = len(CONFIGS)
    n_sc  = len(SCENES)
    slot_w = 0.68 / n_sc

    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor(SURFACE)
    apply_style(ax)

    for ci, key in enumerate(CONFIGS):
        ax.axvspan(ci - 0.5, ci + 0.5,
                   color="#f5f5f3" if ci % 2 == 0 else SURFACE, zorder=0)
        sv = avg.get(key, {})
        ys = []
        for si, scene in enumerate(SCENES):
            if scene not in sv or "ate" not in sv[scene]:
                continue
            y = sv[scene]["ate"]
            x = ci + (si - (n_sc - 1) / 2.0) * slot_w
            ys.append(y)
            kw = scatter_kwargs(key, size=60)
            # scatter doesn't take markeredgewidth; use correct scatter kwargs
            ax.scatter(x, y,
                       c=kw["markeredgecolor"] if kw["color"] == "none" else kw["color"],
                       marker=kw["marker"],
                       s=kw["s"], zorder=kw["zorder"],
                       edgecolors=kw["edgecolors"],
                       linewidths=kw["linewidths"],
                       facecolors=("none" if kw["color"] == "none" else kw["color"]))
            ax.text(x, y + 0.008, scene.replace("_", "\n"),
                    ha="center", va="bottom",
                    fontsize=4.2, color=CONFIG_COLORS[key])
        if ys:
            mu = sum(ys) / len(ys)
            ls = "--" if key in DASHED_CONFIGS else "-"
            ax.hlines(mu, ci - 0.38, ci + 0.38,
                      colors=INK, linewidths=1.8, zorder=4, linestyles=ls)
            ax.text(ci, mu - 0.016, f"μ={mu:.3f}",
                    ha="center", va="top", fontsize=7, fontweight="bold", color=INK)

    # Section dividers: LDR-logexp | LDR-nologexp | HDR-logexp | HDR-nologexp
    for x_div, label_left, label_right in [
        (LDR_LOGEXP_END + 0.5, None, None),
        (LDR_END + 0.5,        None, None),
        (HDR_LOGEXP_END + 0.5, None, None),
    ]:
        ax.axvline(x_div, color=MUTED, linestyle=":", linewidth=1.0, zorder=5)

    ymax = ax.get_ylim()[1]
    ax.text(1.0,  ymax * 0.97, "LDR (logexp)",    fontsize=9, ha="center", va="top", color="#2a78d6",  fontweight="bold")
    ax.text(3.0,  ymax * 0.97, "LDR",             fontsize=9, ha="center", va="top", color="#1baf7a",  fontweight="bold")
    ax.text(5.5,  ymax * 0.97, "HDR (logexp)",    fontsize=9, ha="center", va="top", color="#e34948",  fontweight="bold")
    ax.text(8.0,  ymax * 0.97, "HDR",             fontsize=9, ha="center", va="top", color="#008300",  fontweight="bold")

    ax.set_xticks(range(n_cfg))
    ax.set_xticklabels([CONFIG_LABELS[k] for k in CONFIGS], fontsize=7.5)
    ax.set_ylabel("ATE RMSE ↓", fontsize=10)
    ax.set_title("ATE RMSE per Configuration  (solid mean line; dashed mean = baseline)",
                 fontsize=12, color=INK)
    ax.set_xlim(-0.5, n_cfg - 0.5)
    ax.set_ylim(bottom=0)

    ax.legend(handles=config_legend_handles(), loc="upper right",
              fontsize=7, ncol=2, framealpha=0.9,
              title="Configuration", title_fontsize=8)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "ate_rmse_per_config.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved → {out}")


# ── Plot 2: ATE RMSE vs PSNR — per-config mean ± std ────────────────────────

def plot_ate_vs_psnr(avg):
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor(SURFACE)
    apply_style(ax, grid_axis="both")

    for key in CONFIGS:
        _, _, mx, sx, my, sy = config_stats(avg, key, "psnr", "ate")
        if mx is None:
            continue
        color  = CONFIG_COLORS[key]
        marker = CONFIG_MARKERS[key]
        hollow = CONFIG_HOLLOW[key]
        mfc = "none" if hollow else color

        ct = ax.errorbar(mx, my, xerr=sx, yerr=sy,
                         fmt=marker, color=color,
                         markerfacecolor=mfc, markeredgecolor=color,
                         markersize=9, markeredgewidth=1.2 if hollow else 0.8,
                         ecolor=color, elinewidth=1.2, capsize=4, capthick=1.0,
                         alpha=0.9, zorder=3)
        if key in DASHED_CONFIGS:
            for bar in ct[2]:   # barlinecols (the error bar lines)
                bar.set_linestyle("--")
            for cap in ct[1]:   # caplines
                cap.set_linestyle("--")
        ax.text(mx + 0.06, my, CONFIG_LEGEND_LABELS[key],
                fontsize=6.5, va="center", color=color)

    ax.set_xlabel("PSNR ↑  (dB)", fontsize=10, color=INK2)
    ax.set_ylabel("ATE RMSE ↓", fontsize=10, color=INK2)
    ax.set_title("ATE RMSE vs PSNR — mean ± std across scenes\n(○ = LDR · △ = HDR · hollow = no logexp · dashed bars = baseline)",
                 fontsize=11, color=INK)

    ax.legend(handles=config_legend_handles(), fontsize=7, ncol=1,
              framealpha=0.9, title="Configuration", title_fontsize=8)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "ate_rmse_vs_psnr.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved → {out}")


# ── Plot 3: SSIM vs LPIPS — per-config mean ± std ────────────────────────────

def plot_ssim_vs_lpips(avg):
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor(SURFACE)
    apply_style(ax, grid_axis="both")

    for key in CONFIGS:
        _, _, mx, sx, my, sy = config_stats(avg, key, "ssim_v", "lpips")
        if mx is None:
            continue
        color  = CONFIG_COLORS[key]
        marker = CONFIG_MARKERS[key]
        hollow = CONFIG_HOLLOW[key]
        mfc = "none" if hollow else color

        ct = ax.errorbar(mx, my, xerr=sx, yerr=sy,
                         fmt=marker, color=color,
                         markerfacecolor=mfc, markeredgecolor=color,
                         markersize=9, markeredgewidth=1.2 if hollow else 0.8,
                         ecolor=color, elinewidth=1.2, capsize=4, capthick=1.0,
                         alpha=0.9, zorder=3)
        if key in DASHED_CONFIGS:
            for bar in ct[2]:
                bar.set_linestyle("--")
            for cap in ct[1]:
                cap.set_linestyle("--")
        ax.text(mx + 0.003, my, CONFIG_LEGEND_LABELS[key],
                fontsize=6.5, va="center", color=color)

    ax.set_xlabel("SSIM ↑", fontsize=10, color=INK2)
    ax.set_ylabel("LPIPS ↓", fontsize=10, color=INK2)
    ax.set_title("SSIM vs LPIPS — mean ± std across scenes\nbetter → right and down\n(○ = LDR · △ = HDR · hollow = no logexp · dashed bars = baseline)",
                 fontsize=11, color=INK)

    ax.legend(handles=config_legend_handles(), fontsize=7, ncol=1,
              framealpha=0.9, title="Configuration", title_fontsize=8)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "ssim_vs_lpips.png")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    avg = collect_data()
    plot_ate_per_config(avg)
    plot_ate_vs_psnr(avg)
    plot_ssim_vs_lpips(avg)
