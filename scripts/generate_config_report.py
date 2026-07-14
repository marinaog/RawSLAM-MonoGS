#!/usr/bin/env python3
"""Generate ATE RMSE / PSNR tables (mean +/- std, one column per scene) for the
seven l1_reinhard + use_logexp configurations (A-E, G-H), plus a run-count table.

Reads results/results.csv (built by build_results_csv.py) and writes:
    results/table_ate_rmse.csv
    results/table_psnr.csv
    results/table_run_counts.csv
    results/report.html   (self-contained HTML report with all three tables)

Usage:
    python scripts/generate_config_report.py
"""

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_CSV = os.path.join(ROOT, "results", "results.csv")
REPORT_HTML = os.path.join(ROOT, "results", "report.html")

CONFIG_DESC = {
    "A": ("raw", "perc -", "ssim -", "gw -"),
    "B": ("raw", "perc -", "ssim -", "gw max"),
    "C": ("raw", "perc +", "ssim -", "gw max"),
    "D": ("raw", "perc +", "ssim +", "gw max"),
    "E": ("srgb", "", "ssim n/a", "gw -"),
    "G": ("srgb", "", "ssim -", "gw -"),
    "H": ("srgb", "", "ssim -", "gw max"),
}


def build_masks(df):
    base = (df.loss == "l1_reinhard") & (df.use_logexp == True)  # noqa: E712
    return {
        "A": base & (df.color_space == "raw") & (df.use_perceptual_transform == False)
                  & (df.use_ssim == False) & (df.use_grad_weight == False),
        "B": base & (df.color_space == "raw") & (df.use_perceptual_transform == False)
                  & (df.use_ssim == False) & (df.use_grad_weight == True)
                  & (df.grad_weight_type == "max_grad_weight"),
        "C": base & (df.color_space == "raw") & (df.use_perceptual_transform == True)
                  & (df.use_ssim == False) & (df.use_grad_weight == True)
                  & (df.grad_weight_type == "max_grad_weight"),
        "D": base & (df.color_space == "raw") & (df.use_perceptual_transform == True)
                  & (df.use_ssim == True) & (df.use_grad_weight == True)
                  & (df.grad_weight_type == "max_grad_weight"),
        # E: use_ssim key is absent from config.yml entirely (not explicitly set either way).
        # (No F: no run has use_ssim absent AND grad_weight_type == max_grad_weight --
        # the "_gw"/"_gw_max"-named folders without an explicit use_ssim key store
        # use_grad_weight: true, not the string "max_grad_weight".)
        "E": base & (df.color_space == "srgb") & (df.use_ssim_specified == False)
                  & (df.use_grad_weight == False),
        # G/H: use_ssim explicitly set to false in config.yml (the "_ssimFalse" runs)
        "G": base & (df.color_space == "srgb") & (df.use_ssim_specified == True) & (df.use_ssim == False)
                  & (df.use_grad_weight == False),
        "H": base & (df.color_space == "srgb") & (df.use_ssim_specified == True) & (df.use_ssim == False)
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
            row[scene] = {
                "ate_mean": ate.mean() if len(ate) else None,
                "ate_std": ate.std() if len(ate) > 1 else None,
                "psnr_mean": psnr.mean() if len(psnr) else None,
                "psnr_std": psnr.std() if len(psnr) > 1 else None,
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
    cs, perc, ssim, gw = CONFIG_DESC[key]
    tags = f'<span class="tag cs-{cs}">{cs}</span>'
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


def save_flat_csv(results, scenes, path, fields):
    single_field = fields[0] if len(fields) == 1 else None
    rows = []
    for key in CONFIG_DESC:
        cs, perc, ssim, gw = CONFIG_DESC[key]
        row = {"config": key, "color_space": cs, "perc": perc, "ssim": ssim, "grad_weight": gw}
        for scene in scenes:
            d = results[key][scene]
            if single_field is not None:
                row[scene] = d[single_field]
            else:
                for field in fields:
                    row[f"{scene}_{field}"] = d[field]
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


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
      <span class="pill">loss = l1_reinhard</span>
      <span class="pill">use_logexp = true</span>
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

  <section class="block" id="counts">
    <div class="block-head"><h2>Run counts per config &amp; scene</h2><span class="metric-note">n runs</span></div>
    <div class="table-scroll">{count_table}</div>
  </section>

  <footer>
    Source: <code>results/results.csv</code>, generated from each run's
    <code>psnr/after_opt/final_result.json</code> (PSNR/SSIM/LPIPS) and
    <code>plot/stats_final.json</code> (ATE RMSE). Regenerate with
    <code>python scripts/generate_config_report.py</code>.<br/>
    <strong>ssim n/a</strong> (E): the <code>use_ssim</code> key is absent from
    <code>config.yml</code> entirely. <strong>ssim -</strong> (G, H): <code>use_ssim: false</code>
    is set explicitly (the <code>_ssimFalse</code> runs). There is no row for "srgb, ssim n/a,
    gw max": the <code>_gw</code>/<code>_gw_max</code>-named folders without an explicit
    <code>use_ssim</code> key store <code>use_grad_weight: true</code>, not the string
    <code>max_grad_weight</code>, so they don't match that combination.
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

    ate_table = build_metric_table(results, scenes, scene_labels, "ate", 3, best_ate)
    psnr_table = build_metric_table(results, scenes, scene_labels, "psnr", 2, best_psnr)
    count_table = build_count_table(results, scenes, scene_labels)

    out_dir = os.path.dirname(RESULTS_CSV)
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_ate_rmse.csv"), ["ate_mean"])
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_psnr.csv"), ["psnr_mean"])
    save_flat_csv(results, scenes, os.path.join(out_dir, "table_run_counts.csv"), ["n"])

    html = PAGE_TEMPLATE.format(ate_table=ate_table, psnr_table=psnr_table, count_table=count_table)
    with open(REPORT_HTML, "w") as f:
        f.write(html)

    print(f"Wrote {REPORT_HTML}")
    print(f"Wrote {os.path.join(out_dir, 'table_ate_rmse.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_psnr.csv')}")
    print(f"Wrote {os.path.join(out_dir, 'table_run_counts.csv')}")


if __name__ == "__main__":
    main()
