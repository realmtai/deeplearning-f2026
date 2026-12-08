#!/usr/bin/env python3
"""Generate outcome/spider_graphs.tex.

Five landscape spider (radar) graphs (mean, median, mode, max, min) built in
the style of outcome/spider_graph.example.txt. Each graph contains one
semi-transparent polygon per training run in outcome/data/, over the six
metric columns:

    srrbert_weighted_f1, srrbert_weighted_precision, srrbert_weighted_recall,
    radgraph_simple, radgraph_partial, radgraph_complete

Statistics are computed from the 100 raw rows of each radeval.csv (the
special trailing "mean" row is excluded and used only as a sanity check).
"""

import csv
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "spider_graphs.tex"

METRICS = [
    ("srrbert_weighted_f1", "SRRBERT\\ weighted F1"),
    ("srrbert_weighted_precision", "SRRBERT\\ weighted precision"),
    ("srrbert_weighted_recall", "SRRBERT\\ weighted recall"),
    ("radgraph_simple", "RADGraph simple"),
    ("radgraph_partial", "RADGraph partial"),
    ("radgraph_complete", "RADGraph complete"),
]

RUNS = [
    # folder, legend label
    ("20261206-214703", "Run 1: 1\\% training data (2026-12-06 21:47)"),
    ("20261206-221807", "Run 2: 30\\% training data (2026-12-06 22:18)"),
]

STATS = [
    ("mean", "Mean", statistics.mean),
    ("median", "Median", statistics.median),
    ("mode", "Mode", None),  # handled specially
    ("max", "Maximum", max),
    ("min", "Minimum", min),
]

D = len(METRICS)  # number of dimensions
U = 10            # scale units (each unit = 0.1 metric points)


def mode_of(values):
    counts = Counter(values)
    top = max(counts.values())
    # deterministic tie-break: lowest value among the most frequent ones
    return min(v for v, n in counts.items() if n == top)


def load_run(folder):
    rows, mean_row = [], None
    with open(DATA / folder / "radeval.csv", newline="") as fh:
        for rec in csv.DictReader(fh):
            if rec["index"] == "mean":
                mean_row = {k: float(rec[k]) for k, _ in METRICS}
            else:
                rows.append({k: float(rec[k]) for k, _ in METRICS})
    return rows, mean_row


def polygon(coords_values, radius_scale=None):
    """TikZ closed path through the six axis positions for one series."""
    pts = []
    for i, v in enumerate(coords_values, start=1):
        pts.append(f"({i}*\\A:{{{v:.4f}*\\R}})")
    return "\n    " + " --\n    ".join(pts) + " -- cycle;"


def main():
    runs = {}
    for folder, label in RUNS:
        rows, mean_row = load_run(folder)
        assert len(rows) == 100, f"{folder}: expected 100 rows, got {len(rows)}"
        stats = {}
        for key, name, fn in STATS:
            stats[key] = {
                col: (mode_of([r[col] for r in rows]) if fn is None else fn([r[col] for r in rows]))
                for col, _ in METRICS
            }
        # sanity check: computed mean must match the CSV "mean" row
        for col, _ in METRICS:
            assert abs(stats["mean"][col] - mean_row[col]) < 1e-5, (
                f"{folder}/{col}: computed mean {stats['mean'][col]} != csv mean {mean_row[col]}"
            )
        runs[folder] = {"label": label, "stats": stats}

    # console table
    for stat_key, stat_name, _ in STATS:
        print(f"== {stat_name} ==")
        for folder, _ in RUNS:
            vals = [runs[folder]["stats"][stat_key][col] for col, _ in METRICS]
            print(f"  {folder}: " + "  ".join(f"{v:.4f}" for v in vals))
        print()

    # ---- emit LaTeX ----
    # center each label on its axis, anchored outward so it does not overlap the web
    anchors = ["south west", "south east", "east", "north east", "north west", "west"]
    axes = "\n".join(
        f"  \\path ({i}*\\A:\\L) node (L{i}) [align=center,anchor={anchors[i - 1]}] {{\\small {label}}};".replace("\\L)", "\\L)")
        for i, (_, label) in enumerate(METRICS, start=1)
    )

    fig_envs = []
    for stat_key, stat_name, _ in STATS:
        polys = []
        for j, (folder, _) in enumerate(RUNS):
            vals = [runs[folder]["stats"][stat_key][col] for col, _ in METRICS]
            color = "runone" if j == 0 else "runtwo"
            polys.append(
                f"  \\draw [color={color},line width=1.5pt,opacity=0.8,"
                f"fill={color},fill opacity=0.15]" +
                polygon(vals)
            )
        legend_a = RUNS[0][1]
        legend_b = RUNS[1][1]
        fig = f"""\\begin{{figure}}[p]
  \\centering
  \\begin{{tikzpicture}}[scale=1]
    \\path (0:0cm) coordinate (O); % origin

    % draw the spiderweb axes
    \\foreach \\X in {{1,...,{D}}}{{
      \\draw (\\X*\\A:0) -- (\\X*\\A:\\R);
    }}

    % concentric rings (scale units) with dots
    \\foreach \\Y in {{0,...,{U}}}{{
      \\foreach \\X in {{1,...,{D}}}{{
        \\path (\\X*\\A:\\Y*\\R/{U}) coordinate (D\\X-\\Y);
        \\fill (D\\X-\\Y) circle (1pt);
      }}
      \\draw [opacity=0.3] (0:\\Y*\\R/{U}) \\foreach \\X in {{1,...,{D}}}{{
          -- (\\X*\\A:\\Y*\\R/{U})
      }} -- cycle;
    }}

    % dimension axis labels
{axes}

    % data series
{chr(10).join(polys)}

    % legend
    \\node[anchor=north,font=\\small] at (0,-\\R-0.7cm) {{
      \\textcolor{{runone}}{{\\rule{{1.4cm}}{{2pt}}}}\\enspace {legend_a}\\quad
      \\textcolor{{runtwo}}{{\\rule{{1.4cm}}{{2pt}}}}\\enspace {legend_b}
    }};
  \\end{{tikzpicture}}
  \\caption{{{stat_name} of the six evaluation metrics over the 100 evaluation cases. Each polygon is one training run; the scale runs from 0 (center) to 1 (outer ring).}}
  \\label{{fig:spider-{stat_key}}}
\\end{{figure}}"""
        fig_envs.append(fig)

    doc = f"""% Spider graph comparison of the two evaluation runs in outcome/data/.
% Auto-generated by make_spider_graphs.py (statistics over the 100 rows of
% each radeval.csv), in the style of spider_graph.example.txt.
\\documentclass[11pt]{{article}}
\\usepackage[paper=letterpaper,landscape,margin=1.5cm]{{geometry}}
\\usepackage{{tikz}}

\\definecolor{{runone}}{{RGB}}{{0,102,204}}   % blue
\\definecolor{{runtwo}}{{RGB}}{{204,0,0}}     % red

% number of dimensions and scale units
\\newcommand{{\\D}}{{{D}}}
\\newcommand{{\\U}}{{{U}}}

\\newdimen\\R % maximal diagram radius
\\R=6cm
\\newdimen\\L % radius to put dimension labels
\\L=7.4cm

\\newcommand{{\\A}}{{360/\\D}} % angle between dimension axes

\\begin{{document}}

{chr(10) * 2}
{chr(10).join(fig_envs)}

\\end{{document}}
"""
    OUT.write_text(doc)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()