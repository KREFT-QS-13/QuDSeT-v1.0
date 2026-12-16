"""Table VI: ablations and data variants of QuDSeT-3L.

Test-set MSE, MAE and R^2 in physical units, mean ± standard deviation over the
three training seeds. Predictions in each run's ``results_and_history.h5`` are
stored after the training transform (robust scaling, and log1p for tunnel
couplings); this undoes that transform before scoring.

    python -m src.figures.table_vi
"""
from __future__ import annotations

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

from src.reporting.checkpoints import physical_metrics
from src.reporting.style import INK, INK2, PAGE_W, paper_data, save, style

TASKS = ("E_c", "alpha", "tc_meV")
# Paper header: the printed number is the physical metric times this factor.
SCALE = {
    "E_c": {"MSE": 1e3, "MAE": 1e2},
    "alpha": {"MSE": 1e5, "MAE": 1e3},
    "tc_meV": {"MSE": 1e5, "MAE": 1e3},
}
UNITS = {
    "E_c": {"MSE": r"$10^{-3}$ meV$^2$", "MAE": r"$10^{-2}$ meV"},
    "alpha": {"MSE": r"$10^{-5}$", "MAE": r"$10^{-3}$"},
    "tc_meV": {"MSE": r"$10^{-5}$ meV$^2$", "MAE": r"$10^{-3}$ meV"},
}
METRICS = ("MSE", "MAE", "R2")

# (paper name, directory glob of the three seeds). The pooled row used 8 seed vectors.
ROWS = (
    ("3L-N0", "qudset_weights/70-3L-N0-S1/QDST-70-3L-N0-S1_seed*"),
    ("3L-no-ctx", "qudset_weights/ABL-70-3L-N0-S1_ctx/QDST-70-3L-N0-S1_seed*"),
    ("3L-N0-pooled", "qudset_weights/ABL-pooled-70-3L-N0-S1/QDST-70-3L-N0-S1-pooled_seed*"),
    ("3L-N0-PE2D", "qudset_weights/70-3L-N0-S1/QDST-70-3L-N0-S1-PE2D_seed*"),
    ("3L-N2", "qudset_weights/70-3L-N2-S1/QDST-70-3L-N2-S1_seed*"),
    ("3L-N0-masked", "qudset_weights/70-3L-N0-S1_masked_3p/QDST-70-3L-N0-S1-mask-pts-3_seed*"),
)


def _runs(pattern):
    found = sorted(glob.glob(pattern))
    if len(found) != 3:
        raise FileNotFoundError(f"expected 3 seeds for {pattern}, found {len(found)}")
    return found


def _paper_units(metrics):
    """Copy of one seed's metrics with MSE and MAE in the table's printed units."""
    scaled = {}
    for task, m in metrics.items():
        scaled[task] = {
            "MSE": m["MSE"] * SCALE[task]["MSE"],
            "MAE": m["MAE"] * SCALE[task]["MAE"],
            "R2": m["R2"],
        }
    return scaled


def summarize(rows=ROWS):
    """One dict per model: name, and mean/std over seeds in the table's units."""
    summary = []
    for name, pattern in rows:
        per_seed = [_paper_units(physical_metrics(run)) for run in _runs(pattern)]
        cell = {}
        for task in TASKS:
            cell[task] = {}
            for metric in METRICS:
                vals = np.array([s[task][metric] for s in per_seed], float)
                cell[task][metric] = (float(vals.mean()), float(vals.std(ddof=1)))
        summary.append({"name": name, "cells": cell, "n_seeds": len(per_seed)})
    return summary


def _decimals(stds, min_decimals=2):
    """Digits after the decimal for one column.

    Starts at two, then grows until the smallest positive standard deviation
    still prints as non-zero. The same count is used for every row, as in
    ``example.ipynb``.
    """
    positive = [s for s in stds if s > 0]
    decimals = min_decimals
    if not positive:
        return decimals
    smallest = min(positive)
    while round(smallest, decimals) == 0 and decimals < 8:
        decimals += 1
    return decimals


def formatted_rows(summary):
    """One list of cell strings per model. ``R^2`` keeps three decimals."""
    columns = []
    for task in TASKS:
        for metric in METRICS:
            pairs = [row["cells"][task][metric] for row in summary]
            if metric == "R2":
                columns.append([f"{mean:.3f} ± {std:.3f}" for mean, std in pairs])
            else:
                decimals = _decimals([std for _, std in pairs])
                columns.append([f"{mean:.{decimals}f} ± {std:.{decimals}f}" for mean, std in pairs])
    return [[columns[c][r] for c in range(len(columns))] for r in range(len(summary))]


def format_text(summary):
    header = f"{'model':<16}" + "".join(
        f"{task+' '+m:>22}" for task in ("Ec", "alpha", "tc") for m in METRICS)
    lines = [header]
    for row, cells in zip(summary, formatted_rows(summary)):
        bits = [f"{row['name']:<16}"] + [f"{cell:>22}" for cell in cells]
        lines.append("".join(bits))
    return "\n".join(lines)


def table_figure(summary):
    """The table as printed: model, then MSE / MAE / R^2 for Ec, alpha and tc."""
    style()
    col_labels = ["model"]
    units = [""]
    for task, tex in (("E_c", r"$E_c$"), ("alpha", r"$\alpha$"), ("tc_meV", r"$t_c$")):
        for metric in METRICS:
            col_labels.append(f"{tex} {metric}")
            units.append("" if metric == "R2" else UNITS[task][metric])
    body = []
    for row, cells in zip(summary, formatted_rows(summary)):
        name = row["name"] + (r"$^\dagger$" if row["name"].endswith("pooled") else "")
        body.append([name, *cells])

    fig, ax = plt.subplots(figsize=(PAGE_W, 2.15))
    ax.axis("off")
    table = ax.table(cellText=[units] + body, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(6)
    table.scale(1.0, 1.35)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#e1e0d9")
        cell.set_linewidth(0.4)
        if r == 0:
            cell.set_text_props(color=INK, fontweight="medium")
            cell.set_facecolor("#f4f3ee")
        elif r == 1:
            cell.set_text_props(color=INK2)
            cell.set_facecolor("white")
        else:
            cell.set_facecolor("#f7fbff" if (r % 2) == 0 else "white")
    ax.set_title(r"Table VI. Test set, mean $\pm$ s.d. over three seeds", pad=8, loc="left")
    fig.text(0.01, 0.02,
             r"$\dagger$ seed vectors increased from 4 to 8. "
             r"MSE and MAE are in the units of the second header row; $R^2$ is dimensionless.",
             color=INK2, fontsize=6)
    fig.tight_layout()
    return fig


def main(out_dir=None):
    summary = summarize()
    print(format_text(summary))
    fig = table_figure(summary)
    if out_dir:
        save(fig, out_dir, "table_vi")
    return fig


if __name__ == "__main__":
    main(out_dir=paper_data("table_vi"))
