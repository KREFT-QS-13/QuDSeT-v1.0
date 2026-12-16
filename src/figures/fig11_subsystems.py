"""Fig. 11: parity of each three-dot patch of the five-dot array.

The 4IL model is scored on the 3x3 block of one patch at a time, so patches
are not averaged. Columns are the in-distribution L control, the training L
and the I inside the five-dot device, and the shifted and rotated Ls.

    python -m src.figures.fig11_subsystems

``compute()`` uses the same 9-cut file and ``add_transposed`` path as Fig. 4
(share_fig4). ``main()`` computes then draws.
"""
from __future__ import annotations

import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from src.figures.fig04_gen import COLUMNS, DATA_4IL_CTRL, DATA_5H, GROUPS, I_GATES, LS, RUN_4IL, sketch
from src.reporting.checkpoints import runs_by_seed
from src.reporting.patches import SubsystemPredictor, add_transposed, h5_device_names, read_h5_device, select_subsystem
from src.reporting.style import (AQUA, BLUE, FS_SMALL, INK, MUTED, ORANGE, PAGE_W, TASK_TEX, TASKS, elements,
                                 paper_data, r2, save, style)


def compute(out_dir: str, n: int | None = None, batch: int = 64, seed: int = 42) -> str:
    """4IL model on every three-dot patch of the five-dot devices, plus the 3L control."""
    sensor = 5
    model = SubsystemPredictor(runs_by_seed(RUN_4IL)[seed], "cpu")
    pred_l = {name: {t: [] for t in TASKS} for name in LS}
    gt5 = {t: [] for t in TASKS}
    pred_i = {t: [] for t in TASKS}
    gt_i = {t: [] for t in TASKS}

    with h5py.File(DATA_5H, "r") as f:
        root = f[next(iter(f.keys()))]
        names = h5_device_names(root, n)
        for start in range(0, len(names), batch):
            chunk = [add_transposed(read_h5_device(root[nm])) for nm in names[start:start + batch]]
            for t in TASKS:
                gt5[t].append(np.stack([d[t][0] for d in chunk]))
            for name, gates in LS.items():
                subs, _ = zip(*[select_subsystem(d, gates, sensor) for d in chunk])
                pr = model.predict(list(subs))
                for t in TASKS:
                    pred_l[name][t].append(np.stack([x[t] for x in pr]))
            subs, gts = zip(*[select_subsystem(d, (0, 1, 2), sensor) for d in chunk])
            pr = model.predict(list(subs))
            for t in TASKS:
                pred_i[t].append(np.stack([x[t] for x in pr]))
                gt_i[t].append(np.stack([g[t] for g in gts]))
            print(f"fig 11 five-dot {min(start + batch, len(names))}/{len(names)}")

    out = {f"{t}__gt": np.concatenate(gt5[t]) for t in TASKS}
    for name in LS:
        for t in TASKS:
            out[f"{t}__{name}"] = np.concatenate(pred_l[name][t])
    i_out = {}
    for t in TASKS:
        i_out[f"I__gt_{t}"] = np.concatenate(gt_i[t])
        i_out[f"I__pred_{t}"] = np.concatenate(pred_i[t])

    with h5py.File(DATA_4IL_CTRL, "r") as f:
        root = f[next(iter(f.keys()))]
        names = h5_device_names(root, None)
        chunk = [read_h5_device(root[nm]) for nm in names]
    subs, gts = zip(*[select_subsystem(d, (0, 1, 2), 3) for d in chunk])
    pr = model.predict(list(subs))
    ctrl_out = {f"gt_{t}": np.stack([g[t] for g in gts]) for t in TASKS}
    for t in TASKS:
        ctrl_out[f"pred_{t}__012"] = np.stack([x[t] for x in pr])
    print(f"fig 11 control: {len(chunk)} three-dot devices")

    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "predictions.npz"), **out)
    np.savez(os.path.join(out_dir, "i_patch.npz"), **i_out)
    np.savez(os.path.join(out_dir, "control.npz"), **ctrl_out)
    return out_dir


def _pair(P, ctrl, PI, name, task):
    if name is None:
        return ctrl[f"gt_{task}"], ctrl[f"pred_{task}__012"]
    if name == "I":
        return PI[f"I__gt_{task}"], PI[f"I__pred_{task}"]
    g = list(LS[name])
    return P[f"{task}__gt"][:, g][:, :, g], P[f"{task}__{name}"]


def figure(P, ctrl, PI):
    """Parity figure. ``P`` holds the five L patches, ``PI`` the I, ``ctrl`` the 3L control."""
    style()
    fig = plt.figure(figsize=(PAGE_W, 3.95))
    gs = fig.add_gridspec(5, len(COLUMNS), height_ratios=[0.3, 0.42, 1, 1, 1], hspace=0.12, wspace=0.12)
    sketch_axes = []
    for c, (label, name, grp) in enumerate(COLUMNS):
        color = GROUPS[grp][0]
        ax = fig.add_subplot(gs[1, c])
        kind = "I" if name == "I" else "L"
        gates = None if name is None else (I_GATES if name == "I" else LS[name])
        sketch(ax, gates, color, kind)
        ax.set_title(label, pad=1, color=color, fontweight="bold")
        sketch_axes.append(ax)
        for r, task in enumerate(TASKS):
            ax = fig.add_subplot(gs[r + 2, c])
            gt, pr = _pair(P, ctrl, PI, name, task)
            el = elements(task)
            if task == "tc_meV":
                # Linear axes in µeV. Log axes hide the absolute scatter that sets R^2.
                nn = [(0, 1), (1, 2)] if name == "I" else [(0, 1), (0, 2)]
                nnn = [(0, 2)] if name == "I" else [(1, 2)]
                for es, col in ((nn, ORANGE), (nnn, AQUA)):
                    y = 1e3 * np.concatenate([gt[:, i, j] for i, j in es])
                    p = 1e3 * np.concatenate([pr[:, i, j] for i, j in es])
                    ax.scatter(y, p, s=1.5, color=col, lw=0, alpha=0.7, rasterized=True)
                hi = 1e3 * np.nanmax([np.nanmax(gt[:, i, j]) for i, j in el] + [np.nanmax(pr[:, i, j]) for i, j in el])
                ax.set_xlim(0, hi * 1.05)
                ax.set_ylim(0, hi * 1.05)
                ax.plot([0, hi * 1.05], [0, hi * 1.05], color=MUTED, lw=0.5, ls="--", zorder=0)
                rr = [r2(gt[:, i, j], pr[:, i, j]) for i, j in el]
                ax.text(0.04, 0.97, f"c–v {rr[0]:.2f}\nc–h {rr[1]:.2f}\nv–h {rr[2]:.2f}",
                        transform=ax.transAxes, va="top", color=INK, linespacing=1.1,
                        fontsize=FS_SMALL)
                print(f"{label:16s} tc  c-v {rr[0]:.2f}  c-h {rr[1]:.2f}  v-h {rr[2]:.2f}")
            else:
                diagonal = [(i, j) for i, j in el if i == j]
                off = [(i, j) for i, j in el if i != j]
                for es, col in ((diagonal, BLUE), (off, ORANGE)):
                    y = np.concatenate([gt[:, i, j] for i, j in es])
                    p = np.concatenate([pr[:, i, j] for i, j in es])
                    ax.scatter(y, p, s=1.5, color=col, lw=0, alpha=0.6, rasterized=True)
                allv = np.concatenate([gt[:, i, j] for i, j in el] + [pr[:, i, j] for i, j in el])
                positive = np.abs(allv[allv > 0])
                lo, hi = np.nanpercentile(positive, 0.5), np.nanmax(allv)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.set_xlim(lo, hi * 1.3)
                ax.set_ylim(lo, hi * 1.3)
                ax.plot([lo, hi * 1.3], [lo, hi * 1.3], color=MUTED, lw=0.5, ls="--", zorder=0)
                mean_r2 = float(np.mean([r2(gt[:, i, j], pr[:, i, j]) for i, j in el]))
                ax.text(0.04, 0.96, f"$R^2$={mean_r2:.2f}", transform=ax.transAxes, va="top", color=INK)
                print(f"{label:16s} {task:7s} mean R2 {mean_r2:.2f}")
            ax.tick_params(length=1.5, pad=1)
            ax.set_aspect("equal")
            if c > 0:
                ax.set_yticklabels([])
            else:
                unit = r" ($\mu$eV)" if task == "tc_meV" else ""
                ax.set_ylabel("pred. " + TASK_TEX[task] + unit, labelpad=1)
            if r < 2:
                ax.set_xticklabels([])
            if r == 2 and c == len(COLUMNS) // 2:
                ax.set_xlabel("ground truth")
    for grp in GROUPS:
        cols = [c for c, (_, _, g) in enumerate(COLUMNS) if g == grp]
        x0 = sketch_axes[cols[0]].get_position().x0
        x1 = sketch_axes[cols[-1]].get_position().x1
        y = gs[0, 0].get_position(fig).y1 + 0.002
        fig.add_artist(Line2D([x0 + 0.004, x1 - 0.004], [y, y], color=GROUPS[grp][0], lw=1.6,
                              transform=fig.transFigure))
        fig.text((x0 + x1) / 2, y + 0.008, GROUPS[grp][1], ha="center", va="bottom",
                 color=GROUPS[grp][0], fontweight="bold")
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=3) for c in (BLUE, ORANGE, AQUA)]
    fig.legend(handles, ["diagonal", r"off-diagonal ($t_c$: nearest neighbours)",
                         r"$t_c$ next-nearest (L: v–h, I: outer pair)"],
               loc="lower right", ncol=3, bbox_to_anchor=(1.0, -0.02), handletextpad=0.2)
    return fig


def draw(out_dir: str):
    P = np.load(os.path.join(out_dir, "predictions.npz"))
    ctrl = np.load(os.path.join(out_dir, "control.npz"))
    PI = np.load(os.path.join(out_dir, "i_patch.npz"))
    fig = figure(P, ctrl, PI)
    save(fig, out_dir, "fig11")
    return fig


def main(out_dir=None, n: int | None = None, batch: int = 64, seed: int = 42):
    out_dir = out_dir or paper_data("fig11_subsystems")
    compute(out_dir, n=n, batch=batch, seed=seed)
    return draw(out_dir)


if __name__ == "__main__":
    main()
