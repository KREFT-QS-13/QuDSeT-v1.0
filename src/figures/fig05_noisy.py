"""Fig. 5: the noisy (N2) 3L model on twelve held-out devices, and per-device R^2 over its whole test split.

    python -m src.figures.fig05_noisy [--yscale log]

``compute()`` scores the N2 checkpoint's stored test split (no forward pass: the
predictions and the CSD images they were computed from are stored next to the
weights) and picks the twelve devices at the 50th, 20th, 10th and 0th percentile
of per-device R^2. ``main()`` computes then draws.
"""
from __future__ import annotations

import argparse
import json
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from src.reporting.checkpoints import load_matrices, runs_by_seed
from src.reporting.simulate import noise_level, per_device_r2
from src.reporting.style import (
    AQUA, AXIS, BLUE, COL_W, INK, INK2, MUTED, ORANGE, TASKS, paper_data, save, style,
)

RUN_N2 = "qudset_weights/70-3L-N2-S1/QDST-70-3L-N2-S1_seed*"
PCTL = (50, 20, 10, 0)                          # shown classes A-D: percentiles of the all-element per-device R^2
PER_CLASS = 3                                   # devices per class
POOL = 40                                       # candidates per class: the devices closest to the percentile
TC_NN, TC_HV = [0, 1], [2]                      # t_c flat order: c-v, c-h, v-h

CUTS = ("c–v", "c–h", "v–h")
ROW = ("a", "b", "c", "d")
PANEL_LETTER = ("e", "f", "g", "h")
# Next-nearest (v–h) uses a deep rose so it reads clearly against aqua nearest-neighbour bars.
NNN = "#c9184a"
PANELS = ((("all", "all elements", MUTED),), (("E_c", r"$E_c$", BLUE),), (("alpha", r"$\alpha$", ORANGE),),
          (("tc_nn", r"$t_c$ c–v, c–h", AQUA), ("tc_hv", r"$t_c$ v–h", NNN)))
BIN_W = 0.025
R2_LO = -BIN_W                                      # left edge: one extra bin collecting all devices with R^2 <= 0
EDGE = R2_LO / 2                                    # centre of that bin
FIG_H, SPLIT = 5.95, 0.53                           # figure height; gallery above SPLIT, histograms below
YIELD = 0.75                                        # a device counts as reconstructed above this R^2
CUT_GAP = 0.14                                      # gap between side-by-side cuts in a gallery cell
MARK_SEP = 0.14                                     # min horizontal gap between mark labels (R^2 units)


def compute(out_dir: str, seed: int = 5) -> str:
    """Noisy model on its stored test split: per-device R^2 and the twelve gallery devices.

    Seed 5 reproduces the paper's yields and gallery percentiles most closely.
    """
    run = runs_by_seed(RUN_N2)[seed]
    mats = load_matrices(run, n_dots=3, tasks=TASKS)
    out = {}
    with h5py.File(os.path.join(run, "results_and_history.h5"), "r") as f:
        pred = f["predictions"]
        for task in TASKS:
            out[f"gt_{task}"], out[f"pred_{task}"] = mats[task]
            out[f"z_gt_{task}"] = np.asarray(pred[f"targets_{task}"], float)
            out[f"z_pred_{task}"] = np.asarray(pred[f"outputs_{task}"], float)
        for key, task, cols in (("E_c", "E_c", None), ("alpha", "alpha", None),
                                ("tc_nn", "tc_meV", TC_NN), ("tc_hv", "tc_meV", TC_HV)):
            zy, zp = out[f"z_gt_{task}"], out[f"z_pred_{task}"]
            if cols is not None:
                zy, zp = zy[:, cols], zp[:, cols]
            out[f"r2dev_{key}"] = per_device_r2(zy, zp)
        zy = np.concatenate([out[f"z_gt_{t}"] for t in TASKS], 1)
        zp = np.concatenate([out[f"z_pred_{t}"] for t in TASKS], 1)
        pooled = per_device_r2(zy, zp)
        sig = np.concatenate([noise_level(pred["inputs"][i:i + 250]) for i in range(0, len(pooled), 250)])
        typ = np.abs(sig - np.median(sig))
        show = []
        for q in PCTL:
            cand = (np.argsort(np.abs(pooled - np.percentile(pooled, q)))[:POOL] if q
                    else np.flatnonzero(pooled <= -1.0))
            show.append(sorted(cand[np.argsort(typ[cand])[:PER_CLASS]]))
        show = np.array(show)
        img = np.stack([[pred["inputs"][i][:, 0] for i in row] for row in show])
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "noisy_n2.npz"), r2dev_all=pooled, show=show, img=img,
             pctl=np.array(PCTL), model=os.path.basename(run), **out)
    print(f"fig 5: {len(pooled)} test devices, seed {seed}")
    return out_dir


def cards(ax, cuts, label=False):
    """Three cuts of one device side by side so every CSD (and its label) is fully visible."""
    n = len(cuts)
    for c, im in enumerate(cuts):
        x0 = c * (1.0 + CUT_GAP)
        ax.imshow(im, cmap="gray", interpolation="nearest", extent=(x0, x0 + 1, 0, 1), zorder=c)
        ax.add_patch(Rectangle((x0, 0), 1, 1, fill=False, ec=AXIS, lw=0.5, zorder=c + 0.5))
        if label:
            ax.text(x0 + 0.5, -0.06, CUTS[c], ha="center", va="top", fontsize=5.5, color=INK2, zorder=c + 0.6)
    span = n + (n - 1) * CUT_GAP
    ax.set_xlim(-0.04, span + 0.04)
    ax.set_ylim(-0.42 if label else -0.30, 1.02)
    ax.set_aspect("equal")
    ax.axis("off")


def _fmt_group(letters):
    """≤0 device ids only (the arrow already points at the ≤0 bin); wrap once if long."""
    if len(letters) <= 3:
        return ", ".join(letters)
    mid = (len(letters) + 1) // 2
    return ", ".join(letters[:mid]) + "\n" + ", ".join(letters[mid:])


def _bin_count(v, bins, x):
    """Histogram count in the bin that contains ``x`` (≤0 values mapped to EDGE)."""
    counts, edges = np.histogram(np.where(np.asarray(v) <= 0, EDGE, v), bins)
    i = int(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(counts) - 1))
    return float(counts[i])


def _place_marks(ax, marks, *, top, color, dual=False, placed=None, y_off=None,
                 above_hist=None, bins=None):
    """Device markers: tip always at the device's R^2 (or ≤0 bin); label in clear whitespace.

    ``top=True``: arrows point down (t_c v–h). With ``above_hist``, tips sit just above that
    series' histogram step. ``top=False``: labels below, arrows point up (t_c c–v, c–h).
    """
    if placed is None:
        placed = []
    if y_off is None:
        y_off = 5 if top else -8
    box = dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.92)
    arrow = dict(arrowstyle="-|>", color=color, lw=0.35, mutation_scale=2.8)
    for x, letter in sorted(marks, reverse=True):
        group = "\n" in letter or ", " in letter
        at_floor = float(x) <= EDGE + 1e-9
        if group or at_floor:
            # ≤0: rose from above; aqua d1 etc. fixed under ≤0 (left of c3), not collision-packed.
            if top and dual:
                # Longer top→bottom leader onto the ≤0 bin (c3, d3, d1).
                ax.annotate(letter, (EDGE, 0.75), xycoords=("data", "axes fraction"),
                            xytext=(EDGE, 28), textcoords=("data", "offset points"),
                            ha="center", va="bottom", color=color,
                            fontsize=5.5, linespacing=1.0, annotation_clip=False, bbox=box,
                            arrowprops={**arrow, "shrinkA": 1, "shrinkB": 0})
            else:
                # Aqua d1 etc.: under ≤0 and nudged left so the label clears c3.
                ax.annotate(letter, (EDGE, 0), xycoords=("data", "axes fraction"),
                            xytext=(-10, -10), textcoords="offset points",
                            ha="right", va="top", color=color,
                            fontsize=5.5, linespacing=1.0, annotation_clip=False, bbox=box,
                            arrowprops={**arrow, "shrinkA": 0, "shrinkB": 0})
            continue
        if above_hist is not None:
            # Close to the rose step. c2: three-part polyline (up, across, up) clear of neighbours.
            yh = _bin_count(above_hist, bins, x)
            y_tip = yh + 6
            if letter == "c2":
                x_lab = x - 0.10
                y_el = y_tip + 18
                y_lab = y_el + 40
                verts = [(x, y_tip), (x, y_el), (x_lab, y_el), (x_lab, y_lab)]
                codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]
                ax.add_patch(PathPatch(Path(verts, codes), transform=ax.transData,
                                       facecolor="none", edgecolor=color, lw=0.35,
                                       clip_on=False, zorder=4))
                ax.annotate("", xy=(x, y_tip), xycoords="data",
                            xytext=(x, y_el), textcoords="data",
                            arrowprops={**arrow, "shrinkA": 0, "shrinkB": 0},
                            annotation_clip=False, zorder=4)
                ax.text(x_lab, y_lab, letter, transform=ax.transData, ha="center",
                        va="bottom", color=color, fontsize=5.5, bbox=box, clip_on=False, zorder=5)
            else:
                y_lab = y_tip + (110 if letter == "a3" else 22)
                ax.annotate(letter, xy=(x, y_tip), xycoords="data",
                            xytext=(x, y_lab), textcoords="data",
                            ha="center", va="bottom", color=color, fontsize=5.5,
                            annotation_clip=False, bbox=box, zorder=5,
                            arrowprops={**arrow, "shrinkA": 1, "shrinkB": 1})
            continue
        # Tip at the true R^2 on the axis frame; label may shift only to avoid collisions.
        xt = x
        for prev in placed:
            if abs(xt - prev) < MARK_SEP:
                xt = prev - MARK_SEP
        xt = float(np.clip(xt, 0.14, 0.93))
        placed.append(xt)
        ax.annotate(letter, (x, 1 if top else 0), xycoords=("data", "axes fraction"),
                    xytext=(xt, y_off), textcoords=("data", "offset points"),
                    ha="center", va="bottom" if top else "top", color=color,
                    fontsize=5.5, annotation_clip=False,
                    arrowprops={**arrow, "shrinkA": 0, "shrinkB": 0})


def draw(out_dir: str, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--yscale", choices=["linear", "log"], default="linear", help="count axis of the R^2 histograms")
    args = ap.parse_args([] if argv is None else argv)
    d = np.load(os.path.join(out_dir, "noisy_n2.npz"))
    show, img, pctl = d["show"], d["img"], d["pctl"]
    r2dev = {k: d["r2dev_all"] if k == "all" else d[f"r2dev_{k}"] for p_ in PANELS for k, _, _ in p_}
    style()
    fig = plt.figure(figsize=(COL_W, FIG_H))
    gs = fig.add_gridspec(len(show), 3, left=0.08, right=0.995, top=0.99, bottom=SPLIT + 0.01,
                          wspace=0.12, hspace=0.55)
    # Histograms: room under for bottom marks; legends live in-plot whitespace, so no extra top gap.
    gh = fig.add_gridspec(2, 2, left=0.13, right=0.98, top=SPLIT - 0.025, bottom=0.08,
                          wspace=0.42, hspace=0.48)
    for r, row in enumerate(show):
        for j, k in enumerate(row):
            ax = fig.add_subplot(gs[r, j])
            label_cuts = (r == 0 and j == 0)
            cards(ax, img[r, j], label=label_cuts)
            span = 3 + 2 * CUT_GAP
            y_cap = -0.34 if label_cuts else -0.20
            ax.text(span / 2, y_cap, f"{ROW[r]}{j + 1}: $R^2$ = {r2dev['all'][k]:.2f}",
                    ha="center", va="top", fontsize=6, color=INK2)
            if j == 0:
                ax.text(-0.14, 0.5, f"({ROW[r]}) {pctl[r]:g}th pct.", rotation=90,
                        ha="right", va="center", fontsize=6.5, color=INK)

    bins = np.linspace(R2_LO, 1.0, 42)
    stats, axes = {}, []
    halo = dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.88)
    for h, panel in enumerate(PANELS):
        ax = fig.add_subplot(gh[h // 2, h % 2], sharex=axes[0] if axes else None)
        axes.append(ax)
        n_series = len(panel)
        for s_, (key, lab, color) in enumerate(panel):
            v = r2dev[key]
            med, yld, low = float(np.median(v)), float(np.mean(v > YIELD)), float(np.mean(v <= 0))
            stats[key] = {"median": round(med, 3), "mean": round(float(np.mean(v)), 3), "yield": round(yld, 3),
                          "frac_below": round(low, 3)}
            vc = np.where(v <= 0, EDGE, v)
            if s_ == 0:
                ax.hist(vc, bins, color=color, alpha=0.55 if key == "all" else 0.7, lw=0, zorder=1)
            else:                             # next-nearest: thin outline only (no fill over the aqua bars)
                ax.hist(vc, bins, histtype="step", color=color, lw=0.4, zorder=3)
            if n_series == 1:
                ax.text(0.03, 0.97, f"({PANEL_LETTER[h]}) {lab}", transform=ax.transAxes,
                        va="top", ha="left", fontsize=7.5, color=INK)
                ax.text(0.03, 0.84, f"median {med:.2f}\nyield {100 * yld:.0f}%",
                        transform=ax.transAxes, va="top", ha="left", fontsize=6, color=INK2)
            else:
                # Dual: (h) black; series name in hist color; med/yield black. Left + more vertical gap.
                if s_ == 0:
                    ax.text(0.04, 0.97, f"({PANEL_LETTER[h]})", transform=ax.transAxes,
                            va="top", ha="left", fontsize=7.5, color="black", bbox=halo, zorder=5)
                y0 = 0.83 - 0.24 * s_
                ax.text(0.04, y0, lab, transform=ax.transAxes, va="top", ha="left",
                        fontsize=6.5, color=color, bbox=halo, zorder=5)
                ax.text(0.04, y0 - 0.11, f"med {med:.2f}, yield {100 * yld:.0f}%",
                        transform=ax.transAxes, va="top", ha="left", fontsize=6,
                        color="black", bbox=halo, zorder=5)
            joint = h == 0                    # first panel: class letters, devices of a class within 0.03 merged
            marks = []                        # other panels: only the devices that fail the yield threshold
            for r, row in enumerate(show):
                for j, k in sorted(enumerate(row), key=lambda e: v[e[1]]):
                    x = max(v[k], EDGE)
                    if (h > 0 and v[k] >= YIELD) or (joint and marks and marks[-1][1][0] == ROW[r]
                                                     and abs(marks[-1][0] - x) < 0.03):
                        continue
                    marks.append((x, ROW[r] if joint else f"{ROW[r]}{j + 1}"))
            cut = [m for m in marks if m[0] <= EDGE]   # devices below the shown range: one grouped label
            marks = [m for m in marks if m[0] > EDGE]
            if cut:
                letters = [m[1] for m in cut]
                marks.append((EDGE, letters[0] if len(letters) == 1 else _fmt_group(letters)))
            # (h): aqua t_c nn from below; rose t_c v–h from above, tips near the red step.
            rose = n_series > 1 and s_ == 1
            _place_marks(ax, marks, top=rose, color=INK if n_series == 1 else color,
                         dual=n_series > 1,
                         above_hist=v if rose else None, bins=bins if rose else None)
        ax.axvline(YIELD, color=INK2, lw=0.5, ls=":", zorder=0)
        if args.yscale == "log":
            ax.set_yscale("log")
            ax.set_ylim(0.7, len(r2dev["all"]))
            ax.set_yticks([1, 10, 100, 1000])
            ax.set_yticklabels(["1", "10", "100", "1000"])
            ax.minorticks_off()
        else:
            ax.set_ylim(0, None)
            ax.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
        ax.spines["left"].set_visible(True)
        ax.tick_params(labelsize=7, length=1.5, pad=2)
        if h < 2:
            ax.tick_params(labelbottom=False, pad=10)
        else:
            ax.tick_params(axis="x", pad=12)
        if h % 2 == 0:
            ax.set_ylabel("test devices", fontsize=8, labelpad=2)
    axes[0].set_xlim(R2_LO, 1.0)
    axes[0].set_xticks([EDGE, 0.5, 0.75, 1], labels=[r"$\leq 0$", "0.5", "0.75", "1"])
    for ax in axes[2:]:
        ax.set_xlabel(r"per-device $R^2$", labelpad=2, fontsize=8)

    save(fig, out_dir)
    summary = {"model": str(d["model"]), "shown": show.tolist(), "pctl": pctl.tolist(),
               "shown_r2": {k: [[round(float(r2dev[k][i]), 3) for i in row] for row in show] for k in r2dev}, "hist": stats}
    json.dump(summary, open(os.path.join(out_dir, "noisy_n2.json"), "w"), indent=1)
    print(json.dumps(summary))
    return fig


def main(out_dir=None, seed: int = 5, argv=None):
    out_dir = out_dir or paper_data("fig05_noisy")
    compute(out_dir, seed=seed)
    return draw(out_dir, argv=argv)


if __name__ == "__main__":
    main()
