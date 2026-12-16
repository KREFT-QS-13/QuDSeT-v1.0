"""Fig. 3: dataset gallery (top row), median relative error as cuts are added (left) and R^2 L-glyph maps (right).

    python -m src.figures.fig03_cuts

Single-column figure (placed at \\columnwidth, fonts are final size). Top row: the three measured CSDs (c-v, c-h, v-h)
of two devices side by side, each with a small L-icon of the swept pair and the device resolution underneath.
Left: median relative error |pred - gt| / |gt| (%, log) per element as cuts are added (c-v, +c-h, +v-h), rows E_c,
alpha, t_c sharing one x-axis; line = seed mean, band = range over seeds. Right: L-glyph maps of the same row's task
with all three cuts; each element has the colour of its line on the left, faded toward white as the seed-mean R^2
drops (horizontal gray bar below the glyphs); bold label = seed-mean R^2.

``compute()`` runs QuDSeT-3L (one checkpoint per seed) on every non-empty subset of
the three cuts and writes the arrays ``draw()`` reads; ``main()`` does both in one call.
"""
from __future__ import annotations

import itertools
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from src.reporting.checkpoints import runs_by_seed
from src.reporting.datasets import datapoints, take_cuts
from src.reporting.patches import SubsystemPredictor, load_npz, select_subsystem
from src.reporting.style import (AQUA, AXIS, BLUE, COL_W, GRID, INK, INK2, MAGENTA, MUTED, ORANGE, R2_CMAP, TASK_TEX,
                                 TASKS, YELLOW, elements, paper_data, r2, rmse, save, style)

RUN_3L = "qudset_weights/70-3L-N0-S1/QDST-70-3L-N0-S1_seed*"
DATA_3L = os.path.join("datasets", "70-3L-N0-S1-mr-test-1k")
N_PAPER_TEST = 1000
N_TRAIN_POOL = 40000   # runs were trained on dataset_size=40000 devices (indices 0..39999)
SEEDS = (5, 13, 42)
GALLERY = (58, 25)

EDGES = ((0, 1), (0, 2), (1, 2))                        # c-v, c-h, v-h
ACTIVE = (EDGES[:1], EDGES[:2], EDGES)                  # cuts fed at each step (same for every row)
FIG_W = COL_W                                           # single column: the figure is placed at \columnwidth, no rescaling
KBT_MEV = 8.617333e-5 * 0.1 * 1e3     # k_B T in meV at the simulated temperature of 0.1 K (8.6 ueV)
GRAY_CMAP = LinearSegmentedColormap.from_list("fade", ["white", "#444444"])   # R^2 bar: colours fade toward white

GALLERY_H = 0.68        # extra figure height (in) taken by the gallery row
GALLERY_SIDE = 0.42     # CSD panel side (in)
GALLERY_ICON = 0.16     # swept-pair icon height (in)
GALLERY_DEV = 0.14      # extra gap (in) between the two devices of the gallery


def compute(out_dir: str, n: int | None = N_PAPER_TEST, seeds=SEEDS, data: str = DATA_3L) -> str:
    """QuDSeT-3L on every non-empty subset of the three cuts. Writes one npz per seed.

    Devices are the first ``n`` (default 1,000) of ``datasets/70-3L-N0-S1-mr-test-1k``,
    the set the published figure was scored on.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths = datapoints(data, n)
    print(f"fig 3: {len(paths)} devices from {data}")
    devices = [load_npz(p) for p in paths]
    loaded = [select_subsystem(d, (0, 1, 2), 3) for d in devices]
    subs, gts = zip(*loaded)
    gt = {f"gt_{t}": np.stack([g[t] for g in gts]) for t in TASKS}
    subsets = [s for k in (1, 2, 3) for s in itertools.combinations(range(3), k)]
    by_seed = runs_by_seed(RUN_3L)
    for seed in seeds:
        pred = SubsystemPredictor(by_seed[seed], "cpu")
        out = dict(gt)
        for s in subsets:
            pr = pred.predict([take_cuts(x, s) for x in subs])
            key = "".join(map(str, s))
            for t in TASKS:
                out[f"pred_{t}__{key}"] = np.stack([x[t] for x in pr])
            print(f"fig 3 seed {seed} subset {key}: {len(devices)} devices")
        np.savez(
            os.path.join(out_dir, f"3l_subsets_mr1k_s{seed}.npz"),
            subsets=np.array(["".join(map(str, s)) for s in subsets]),
            **out,
        )
    gallery = {"ids": np.array(GALLERY)}
    for i in GALLERY:
        gallery[f"sig_{i}"] = subs[i]["signal_raw"][0]
    np.savez(os.path.join(out_dir, "gallery.npz"), **gallery)
    return out_dir


def _point(out_dir, i):
    """The three measured CSDs (c-v, c-h, v-h) of gallery device i, shape (3, H, W)."""
    with np.load(os.path.join(out_dir, "gallery.npz")) as f:
        return f[f"sig_{i}"]


def _point_ids(out_dir):
    """Datapoint ids (dense, sparse) of the two gallery devices stored in ``gallery.npz``."""
    return [int(v) for v in np.load(os.path.join(out_dir, "gallery.npz"))["ids"]]


def _gallery_icon(ax, pair):
    """Small L-glyph of one swept pair: ORANGE edge and nodes, the third node GRID (fig_gen.csd_row style)."""
    for q in POS:
        ax.add_patch(Circle(q, 0.17, facecolor=GRID, edgecolor="none"))
    ax.plot(*zip(POS[pair[0]], POS[pair[1]]), color=ORANGE, lw=1.0, zorder=1)
    for q in (POS[pair[0]], POS[pair[1]]):
        ax.add_patch(Circle(q, 0.17, facecolor=ORANGE, edgecolor="none", zorder=2))
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(-0.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def gallery_row(fig, H, ids, out_dir):
    """Top row: two devices x their three CSDs (c-v, c-h, v-h), swept-pair icon below each CSD."""
    gap = (0.95 * FIG_W - 6 * GALLERY_SIDE - GALLERY_DEV) / 5   # fill the same width as the panels below
    x0 = 0.03 * FIG_W
    top = H - 0.01
    for g, i in enumerate(ids):
        sig = _point(out_dir, i)
        gx = x0 + g * (3 * GALLERY_SIDE + 3 * gap + GALLERY_DEV)
        iy = top - GALLERY_SIDE - 0.02 - GALLERY_ICON
        for c, pair in enumerate(EDGES):
            x = gx + c * (GALLERY_SIDE + gap)
            ax = fig.add_axes([x / FIG_W, (top - GALLERY_SIDE) / H, GALLERY_SIDE / FIG_W, GALLERY_SIDE / H])
            img = sig[c]
            lo, hi = np.percentile(img, [1, 99])
            ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.5)
                sp.set_color(AXIS)
            _gallery_icon(fig.add_axes([x / FIG_W, iy / H, GALLERY_SIDE / FIG_W, GALLERY_ICON / H]), pair)


def med_rel_pct(d, task, subset, e):
    """Median relative error |pred - gt| / |gt| in %, devices with gt = 0 left out; alpha pools both directions."""
    gt = d[f"gt_{task}"]
    pr = np.broadcast_to(gt.mean(0), gt.shape) if subset is None else d[f"pred_{task}__{subset}"]   # None: mean of gt
    err = []
    for i, j in ({e, e[::-1]} if task == "alpha" else {e}):
        keep = gt[:, i, j] != 0
        err.append(np.abs(pr[keep, i, j] - gt[keep, i, j]) / np.abs(gt[keep, i, j]))
    return 100.0 * float(np.median(np.concatenate(err)))


POS = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])   # c, v, h
NAMES = ("c", "v", "h")
RAD = 0.13
NORM = Normalize(0.0, 1.0)
FMT = {"E_c": lambda x: f"{x:.2f}", "tc_meV": lambda x: f"{1e3 * x:.1f}", "alpha": lambda x: f"{1e3 * x:.1f}"}
UNIT = {"E_c": "RMSE in meV", "tc_meV": r"RMSE in $\mu$eV", "alpha": r"RMSE $\times10^{-3}$"}
CENTROID = POS.mean(0)


def _label(ax, xy, r2v, err, task, dx, dy):
    # Paper-tuned: R^2 sits just outside the node/edge (offset in points).
    kw = dict(xy=xy, xytext=(dx, dy), textcoords="offset points", ha="center", va="center",
              fontsize=6.5, clip_on=False, annotation_clip=False)
    if err is None:                                         # R^2 only, one line
        ax.annotate(f"{r2v:.2f}", color=INK, fontweight="bold", **kw)
        return
    ax.annotate(f"{r2v:.2f}\n", color=INK, fontweight="bold", **kw)
    ax.annotate(f"\n{FMT[task](err)}", color=INK2, **kw)


def _node(ax, i, color):
    ax.add_patch(Circle(POS[i], RAD, facecolor=color, edgecolor=AXIS if color == "white" else "white",
                        lw=1.0, zorder=3))
    ax.text(*POS[i], NAMES[i], ha="center", va="center", fontsize=7, zorder=4,
            color="white" if color != "white" else INK2)


def _out(i, dist=22):
    """Radial offset (pt) from a corner node away from the L centroid."""
    v = POS[i] - CENTROID
    v = v / np.linalg.norm(v)
    return dist * v[0], dist * v[1]


def _perp(a, b, dist=13):
    """Outward offset (pt) for an edge midpoint label."""
    v = POS[b] - POS[a]
    n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    if np.dot((POS[a] + POS[b]) / 2 + 0.01 * n - CENTROID, n) < 0:
        n = -n
    return dist * n[0], dist * n[1]


def fade(color, v):
    """`color` mixed toward white as v (R^2) drops from 1 to 0."""
    f = min(max(v, 0.0), 1.0)
    return tuple(1.0 - f * (1.0 - c) for c in to_rgb(color))


def panel(ax, task, gt, pr, shrink=16, show_rmse=True, title=True, r2s=None, colors=None):
    """`r2s` {element: R^2} overrides the per-device R^2 (e.g. a seed mean); `colors` {element: colour} draws
    each element in its own colour faded by R^2 instead of the blue R^2 colormap."""
    stats = {e: (r2(gt[:, e[0], e[1]], pr[:, e[0], e[1]]) if r2s is None else r2s[e],
                 rmse(gt[:, e[0], e[1]], pr[:, e[0], e[1]]) if show_rmse else None)
             for e in elements(task)}
    col = (lambda v, e: R2_CMAP(NORM(max(v, 0.0)))) if colors is None else (lambda v, e: fade(colors[e], v))
    if task in ("E_c", "tc_meV"):
        for (i, j), (v, err) in stats.items():
            if i == j:
                continue
            ax.plot(*zip(POS[i], POS[j]), color=col(v, (i, j)), lw=4.0, solid_capstyle="round", zorder=1)
            # Paper: edge labels at 9 pt (R^2-only) / 13 pt (with RMSE); c–v nudged left.
            dx, dy = _perp(i, j, 13 if err is not None else 9)
            if {i, j} == {0, 1}:
                dx -= 2.5
            _label(ax, (POS[i] + POS[j]) / 2, v, err, task, dx, dy)
    elif colors is not None:                                # paper figure: one line per pair, labelled with the mean R^2
        for a_, b_ in ((0, 1), (0, 2), (1, 2)):
            v = 0.5 * (stats[(a_, b_)][0] + stats[(b_, a_)][0])
            ax.plot(*zip(POS[a_], POS[b_]), color=fade(colors[(a_, b_)], v), lw=4.0, solid_capstyle="round", zorder=1)
            dx, dy = _perp(a_, b_, 9)
            if {a_, b_} == {0, 1}:
                dx -= 2.5
            _label(ax, (POS[a_] + POS[b_]) / 2, v, None, task, dx, dy)
    for i in range(3):
        if (i, i) in stats:
            v, err = stats[(i, i)]
            _node(ax, i, col(v, (i, i)))
            # Paper: corners at 12 pt (R^2-only) / 22 pt (with RMSE); vv pulled closer to v.
            if err is not None:
                dist = 22
            else:
                dist = 9 if i == 1 else 12
            _label(ax, POS[i], v, err, task, *_out(i, dist))
        else:
            _node(ax, i, "white")
    if title:
        ax.set_title(TASK_TEX[task] + f"  ({UNIT[task]})", pad=0)
    # Tight limits so the L fills the panel; keeps point-offsets visually next to the glyph.
    ax.set_xlim(-0.65, 1.65)
    ax.set_ylim(-0.60, 1.65)
    ax.set_aspect("equal")
    ax.axis("off")


STEPS = (None, "0", "01", "012")               # no cut (predict the mean), c-v, then +c-h, then +v-h
XT = ("None\n(prior)", "c–v", "+c–h", "+v–h")
VIOLET = "#4a3aa7"
# load order = legend order: off-diagonal cv, ch, hv, then diagonal cc, vv, hh
SERIES = [("c–v", (0, 1), BLUE, "--"), ("c–h", (0, 2), ORANGE, "--"), ("v–h", (1, 2), AQUA, "--"),
          ("cc", (0, 0), YELLOW, "-"), ("vv", (1, 1), MAGENTA, "-"), ("hh", (2, 2), VIOLET, "-")]


def draw(out_dir: str, seeds=SEEDS):
    style()
    ids = _point_ids(out_dir)
    ds = [np.load(os.path.join(out_dir, f"3l_subsets_mr1k_s{s}.npz")) for s in seeds]
    H0 = 4.3                                        # height of the cuts + glyph layout (as in the paper before the gallery)
    H = H0 + GALLERY_H                              # the gallery is added on top, the rest keeps its absolute size
    fig = plt.figure(figsize=(FIG_W, H))
    gallery_row(fig, H, ids, out_dir)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.08)      # relative-error rows / glyphs
    left = outer[0].subgridspec(3, 1, hspace=0.18)
    right = outer[1].subgridspec(3, 1, hspace=0.18)

    axes, table, x = [], {}, np.arange(len(STEPS))
    colors = {}
    for _, e, color, _ in SERIES:
        colors[e] = colors[e[::-1]] = color
    for row, t in enumerate(TASKS):                                             # same row = same task on both sides
        ax = fig.add_subplot(left[row], sharex=axes[0] if axes else None)
        axes.append(ax)
        table[t] = {}
        for name, e, color, ls in SERIES:
            if t == "tc_meV" and e[0] == e[1]:
                continue
            v = np.array([[med_rel_pct(d, t, s, e) for s in STEPS] for d in ds])       # (seed, step)
            table[t][name] = [float(f"{a:.4g}") for a in v.mean(0)]
            ax.fill_between(x, v.min(0), v.max(0), color=color, alpha=0.18, lw=0)
            ax.plot(x, v.mean(0), ls, color=color, marker="o", ms=2.5, lw=1.1, label=name)
        if t == "tc_meV":                           # thermal width relative to the mean v-h coupling, which is below k_B T
            g = np.concatenate([d[f"gt_{t}"][:, 1, 2] for d in ds])
            thermal = 100.0 * KBT_MEV / float(g.mean())
            table[t]["thermal k_BT/<t_c v-h>"] = float(f"{thermal:.4g}")
            ax.axhline(thermal, color=AQUA, ls=(0, (5, 3)), lw=0.9, zorder=0)
            ax.text(3.2, thermal * 1.08, r"$k_BT/\langle t_c^{vh}\rangle$", color=AQUA, ha="right", va="bottom")
        ax.set_yscale("log")
        ax.set_ylabel(f"{TASK_TEX[t]} med. rel. err. (%)")
        ax.set_xlim(-0.25, 3.25)
        ax.tick_params(labelbottom=False)
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))         # 1-2-5 ticks, plain numbers
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        r2s = {}
        for e in elements(t):
            vals = [r2(d[f"gt_{t}"][:, e[0], e[1]], d[f"pred_{t}__012"][:, e[0], e[1]]) for d in ds]
            r2s[e] = float(np.mean(vals))
        table[t]["R2_all_cuts"] = {f"{NAMES[i]}{NAMES[j]}": round(v, 4) for (i, j), v in r2s.items()}
        panel(fig.add_subplot(right[row]), t, ds[0][f"gt_{t}"], ds[0][f"pred_{t}__012"], shrink=9,
              show_rmse=False, title=False, r2s=r2s, colors=colors)
    axes[-1].set_xticks(x, XT)
    axes[-1].tick_params(labelbottom=True)                                      # only the bottom row is labelled
    axes[-1].set_xlabel("cuts fed")
    n_ser = {t: sum(k != "R2_all_cuts" and not k.startswith("thermal") for k in v) for t, v in table.items()}
    assert n_ser == {"E_c": 6, "alpha": 6, "tc_meV": 3}, f"t_c is the only task without diagonal series: {n_ser}"

    fig.subplots_adjust(left=0.17, right=0.98, top=0.925 * H0 / H, bottom=0.12 * H0 / H)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, (H0 - 0.04) / H), ncol=6, handlelength=1.8,
               columnspacing=0.8)                                    # just below the gallery
    fig.canvas.draw()
    lb = axes[-1].xaxis.label.get_window_extent().transformed(fig.transFigure.inverted())
    yc = 0.5 * (lb.y0 + lb.y1)                                                    # "cuts fed" baseline: R^2 label shares it
    cax = fig.add_axes([0.66, yc + 0.3 / H, 0.28, 0.047 / H])                     # thin horizontal gray bar above its label
    cb = fig.colorbar(ScalarMappable(NORM, GRAY_CMAP), cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    fig.text(0.66 + 0.14, yc, r"$R^2$", ha="center", va="center")
    cb.ax.tick_params(length=2)
    cb.outline.set_linewidth(0.4)
    save(fig, out_dir)
    json.dump(table, open(os.path.join(out_dir, "cuts_glyph.json"), "w"), indent=1)
    print(json.dumps(table))
    return fig


def main(out_dir=None, n: int | None = N_PAPER_TEST, seeds=SEEDS, data: str = DATA_3L):
    out_dir = out_dir or paper_data("fig03_cuts")
    compute(out_dir, n=n, seeds=seeds, data=data)
    return draw(out_dir, seeds=seeds)


if __name__ == "__main__":
    main()
