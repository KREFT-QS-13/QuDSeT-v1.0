"""Fig. 4: zero-shot 5-dot reconstruction with QuDSeT-4IL on L / I patches (share_fig4).

    python -m src.figures.fig04_gen

(a) one CSD per predicted dot pair of the device; (b) pooled R^2 per patch type; (c)-(e) per-element median relative
error (left) and R^2 (right) of alpha, t_c and E_c drawn on the 5-dot device graph.

``compute()`` matches ``share_fig4/generate_predictions.py``: the 4IL checkpoint on
every L and the I of the 9-cut 5H set (``add_transposed`` fills in reverse cut
orientations), plus the sibling 3-dot control with every non-empty cut subset.
``main()`` computes then draws.
"""
from __future__ import annotations

import glob
import itertools
import os
import warnings

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Circle, Wedge

from src.reporting.checkpoints import runs_by_seed
from src.reporting.datasets import datapoints, take_cuts
from src.reporting.patches import (SubsystemPredictor, add_transposed, cut_index, enumerate_ls, h5_device_names,
                                   load_npz, read_h5_device, select_subsystem)
from src.reporting.style import (AQUA, AXIS, BLUE, COL_W, FS_SMALL, GRID, INK, INK2, MUTED, ORANGE, R2_CMAP,
                                 TASK_TEX, TASKS, elements, paper_data, r2, save, style)

RUN_4IL = "qudset_weights/70-4IL-N0-S1/QDST-70-4IL-N0-S1_seed*"
DATA_5H = os.path.join("datasets", "70-5IL-N0-S1", "70-5H-4IL-9cut.h5")
DATA_4IL_CTRL = os.path.join("datasets", "70-5IL-N0-S1", "70-3L-4IL-N0-S1-ctrl.h5")

POSITIONS_5H = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0]]   # bottom row x=0..2, top row x=0..1
POS = np.array(POSITIONS_5H)
SENSOR = np.array([-0.5, 0.0])
N = len(POS)

LS = enumerate_ls(POSITIONS_5H)
L_LABEL = {"L1_c0v3h1": "L", "L2_c1v4h2": "L$'$ (shifted)", "L3_c1v4h0": r"L rot. 90$^\circ$",
           "L4_c3v0h4": r"L rot. 270$^\circ$", "L5_c4v1h3": r"L rot. 180$^\circ$"}
I_GATES = (0, 1, 2)   # I-shaped triple of the 5H device: dots (0,0),(1,0),(2,0), slot order left to right
GROUPS = {"ctrl": ("#6a4c93", "in distribution"),
          "dots": ("#b8860b", "out of distribution: more dots"),
          "geom": ("#c2185b", "out of distribution: geometry")}
# (title, L name | "I" | None for control, group); L270 is left out of the figure
COLUMNS = [("L control", None, "ctrl"), ("L", "L1_c0v3h1", "dots"), ("I", "I", "dots"),
           ("L$'$ (shifted)", "L2_c1v4h2", "geom"), (r"L rot. 90$^\circ$", "L3_c1v4h0", "geom"),
           (r"L rot. 180$^\circ$", "L5_c4v1h3", "geom")]
VAL_CMAP = LinearSegmentedColormap.from_list("val", ["#f0efec", "#9ec5f4", "#3987e5", "#184f95", "#0d366b"])
R2N = Normalize(0, 1)


def pairs_in_ls():
    s = set()
    for g in [*LS.values(), I_GATES]:
        for a in g:
            for b in g:
                if a != b:
                    s.add((min(a, b), max(a, b)))
    return sorted(s)


def merge_views(P, PI, t):
    """(N,5,5) prediction: mean over every view covering an element: all five Ls and the I patch."""
    stack = []
    for name, g in LS.items():
        a = np.full(P[f"{t}__gt"].shape, np.nan)
        a[:, np.asarray(g)[:, None], np.asarray(g)[None, :]] = P[f"{t}__{name}"]
        stack.append(a)
    a = np.full(P[f"{t}__gt"].shape, np.nan)
    a[:, np.asarray(I_GATES)[:, None], np.asarray(I_GATES)[None, :]] = PI[f"I__pred_{t}"]
    stack.append(a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(stack), 0)


PRED_PAIRS = pairs_in_ls()
MASKED = [(i, j) for i in range(N) for j in range(i + 1, N) if (i, j) not in PRED_PAIRS]


def base(ax, title):
    for i, j in MASKED:
        ax.plot(*zip(POS[i], POS[j]), ls=":", color=AXIS, lw=0.8, zorder=0)
    ax.add_patch(Wedge(SENSOR, 0.2, -90, 90, facecolor="white", edgecolor=MUTED, lw=0.8, ls="--"))   # half disc
    ax.text(SENSOR[0] + 0.07, 0, "S", ha="center", va="center", color=MUTED)
    ax.set_xlim(-0.5, 2.26)
    ax.set_ylim(-0.5, 1.27)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, pad=2)


def nodes(ax, colors, labels=None):
    for i in range(N):
        ax.add_patch(Circle(POS[i], 0.21, facecolor=colors[i], edgecolor="white", lw=1.0, zorder=3))
        if labels is not None:
            ax.text(*POS[i], labels[i], fontsize=FS_SMALL, ha="center", va="center", zorder=4,
                    color="white" if np.mean(colors[i][:3]) < 0.55 else INK)


def _metric(gt, pr, i, j, task, fn):
    if task == "alpha" and i != j:              # alpha edges: mean over both directions
        return 0.5 * (fn(gt[:, i, j], pr[:, i, j]) + fn(gt[:, j, i], pr[:, j, i]))
    return fn(gt[:, i, j], pr[:, i, j])


def metric_panel(ax, gt, pr, task, title, fn, cmap, norm, fmt, clip_low=None):
    base(ax, title)
    col = lambda v: cmap(norm(v if clip_low is None else max(v, clip_low)))
    for i, j in PRED_PAIRS:
        if task == "tc_meV" and (i, j) == (I_GATES[0], I_GATES[2]):   # outer I pair: no physical tunnel coupling
            continue
        v = _metric(gt, pr, i, j, task, fn)
        if (i, j) == (I_GATES[0], I_GATES[2]):      # outer I pair: arc below the row, not through the middle dot
            t = np.linspace(0, 1, 40)
            ax.plot(POS[i][0] + (POS[j][0] - POS[i][0]) * t, -0.4 * np.sin(np.pi * t), color=col(v), lw=3.2,
                    solid_capstyle="round", zorder=1)
            mid = np.array([POS[i][0] + 0.5 * (POS[j][0] - POS[i][0]), -0.4])
        else:
            ax.plot(*zip(POS[i], POS[j]), color=col(v), lw=3.2, solid_capstyle="round", zorder=1)
            diag = abs(POS[i][0] - POS[j][0]) > 0 and abs(POS[i][1] - POS[j][1]) > 0
            a, b = (POS[i], POS[j]) if POS[i][1] < POS[j][1] else (POS[j], POS[i])   # a = lower end
            mid = a + (0.3 if diag else 0.5) * (b - a)
        ax.text(*mid, fmt(v), fontsize=FS_SMALL, ha="center", va="center", color=INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    if task == "tc_meV":
        nodes(ax, ["white"] * N)
        for i in range(N):
            ax.patches[-N + i].set_edgecolor(AXIS)
    else:
        v = [_metric(gt, pr, i, i, task, fn) for i in range(N)]
        nodes(ax, [col(x) for x in v], [fmt(x) for x in v])


RMSE_CMAP = LinearSegmentedColormap.from_list("rmse", ["#fbe3d8", "#f3a481", "#eb6834", "#b8461c", "#7a2a0c"])
REL_N = LogNorm(1, 100)    # median relative error in %, one log scale for all three quantities (alpha ~2%, t_c ~60%)
REL_FMT = lambda v: f"{v:.0f}"
TRAIN_L = "L1_c0v3h1"      # the only L with the training patch's geometry (corner bottom left, as the 3L/4IL data)


def med_rel_err(y, p):
    """Median over devices of |p - y| / |y| in %: one dimensionless scale for E_c, t_c and alpha, robust to the few
    devices with large couplings that dominate an RMSE. Devices with y = 0 (uncoupled t_c) are left out."""
    ok = y != 0
    return 100 * float(np.median(np.abs(p[ok] - y[ok]) / np.abs(y[ok])))


def patch_row(ax):
    """{L, I, L', ...}: the three-dot sub-systems on the 5-dot device. Training geometry (L, I): dots with a coloured
    edge (Fig. 10 style); geometrically unseen Ls: dots without an edge. Colours as the groups of Fig. 10."""
    items = [(L_LABEL[TRAIN_L], LS[TRAIN_L], "dots", "L"), ("I", I_GATES, "dots", "I")] + \
            [(L_LABEL[n], g, "geom", "L") for n, g in LS.items() if n != TRAIN_L]
    step, x = 3.0, 0.0
    ax.text(x - 0.55, 0.5, r"$\{$", fontsize=30, ha="center", va="center", color=INK2)
    for k, (label, g, grp, kind) in enumerate(items):
        col = GROUPS[grp][0]
        P = POS[list(g)] + [x, 0]
        for p in POS:
            ax.add_patch(Circle(p + [x, 0], 0.2, facecolor=GRID, edgecolor="none"))
        ax.plot(*zip(*P[[0, 1, 2] if kind == "I" else [1, 0, 2]]), color=col, lw=1.4, zorder=1)
        for j, p in enumerate(P):
            if grp == "dots":
                ax.add_patch(Circle(p, 0.2, facecolor=col if j == 0 else "white", edgecolor=col, lw=1.0, zorder=2))
            else:
                ax.add_patch(Circle(p, 0.2, facecolor=col, alpha=1.0 if j == 0 else 0.45, edgecolor="none", zorder=2))
        ax.text(x + 1, -0.55, label, ha="center", va="top", color=col)
        if k < len(items) - 1:
            ax.text(x + 2.45, -0.15, ",", fontsize=14, ha="center", va="baseline", color=INK2)
        x += step
    ax.text(x - step + 2.55, 0.5, r"$\}$", fontsize=30, ha="center", va="center", color=INK2)
    ax.set_xlim(-1.0, x - step + 3.0); ax.set_ylim(-0.9, 1.4); ax.set_aspect("equal"); ax.axis("off")


TAB_COLS = [r"$E_{c}^{\mathrm{nn}}$", r"$E_c$", r"$\alpha$", r"$t_c$", r"$t_c'$"]
TAB_NAMES = {None: "L (control)", "L1_c0v3h1": "L", "I": "I", "L2_c1v4h2": "L$'$", "L3_c1v4h0": r"L 90$^\circ$",
             "L5_c4v1h3": r"L 180$^\circ$"}


def patch_r2(P, ctrl, PI, name):
    """Pooled R^2 per quantity for one patch: E_c nearest-neighbour off-diagonal, E_c diagonal, alpha, t_c nn, t_c nnn."""
    nn, nnn = ([(0, 1), (1, 2)], [(0, 2)]) if name == "I" else ([(0, 1), (0, 2)], [(1, 2)])
    res = []
    for t, es in (("E_c", nn), ("E_c", [(i, i) for i in range(3)]), ("alpha", elements("alpha")),
                  ("tc_meV", nn), ("tc_meV", nnn)):
        if name is None:
            gt, pr = ctrl[f"gt_{t}"], ctrl[f"pred_{t}__012"]
        elif name == "I":
            gt, pr = PI[f"I__gt_{t}"], PI[f"I__pred_{t}"]
        else:
            g = list(LS[name])
            gt, pr = P[f"{t}__gt"][:, g][:, :, g], P[f"{t}__{name}"]
        res.append(r2(np.concatenate([gt[:, i, j] for i, j in es]), np.concatenate([pr[:, i, j] for i, j in es])))
    return res


def table_panel(fig, rect, P, ctrl, PI):
    """Panel (a): rows = patches (glyph + name), columns = pooled R^2 per quantity."""
    ax = fig.add_axes(rect)
    nr, gw, nw, cw = len(COLUMNS), 0.55, 1.05, 0.62
    W, H = gw + nw + 5 * cw, nr + 0.9
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    for k, h in enumerate(TAB_COLS):
        ax.text(gw + nw + (k + 0.5) * cw, 0.45, h, ha="center", va="center")
    for r, (label, name, grp) in enumerate(COLUMNS):
        y = r + 0.9
        col = GROUPS[grp][0]
        gax = ax.inset_axes([0.0, (H - y - 0.95) / H, gw / W, 0.9 / H])
        sketch(gax, None if name is None else (I_GATES if name == "I" else LS[name]), col, "I" if name == "I" else "L")
        ax.text(gw + 0.05, y + 0.5, TAB_NAMES[name], ha="left", va="center", color=col)
        for k, v in enumerate(patch_r2(P, ctrl, PI, name)):
            fc = R2_CMAP(R2N(max(v, 0.0)))
            ax.add_patch(plt.Rectangle((gw + nw + k * cw + 0.02, y + 0.03), cw - 0.04, 0.94, fc=fc, ec="none"))
            ax.text(gw + nw + (k + 0.5) * cw, y + 0.5, f"{v:.2f}", ha="center", va="center",
                    color="white" if np.mean(fc[:3]) < 0.55 else INK)
    return ax


def csd_row(fig, H, top, width, data):
    """Panel (a): one CSD per predicted pair of the device (one orientation each) with a glyph of the pair below."""
    n = len(PRED_PAIRS)
    gap = 0.012
    w = (1 - (n - 1) * gap) / n
    side = w * COL_W
    for k, (a, b) in enumerate(PRED_PAIRS):
        try:
            c = cut_index(data["cuts"][0], a, b)
        except KeyError:
            c = cut_index(data["cuts"][0], b, a)
        img = data["signal_raw"][0, c]
        x0 = k * (w + gap)
        ax = fig.add_axes([x0, 1 - (top + side) / H, w, side / H])
        lo, hi = np.percentile(img, [1, 99])
        ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color(AXIS)
        gh = side * 0.62
        gax = fig.add_axes([x0, 1 - (top + side + 0.03 + gh) / H, w, gh / H])
        for q in POS:
            gax.add_patch(Circle(q, 0.17, facecolor=GRID, edgecolor="none"))
        gax.plot(*zip(POS[a], POS[b]), color=ORANGE, lw=1.0, zorder=1)
        for q in (POS[a], POS[b]):
            gax.add_patch(Circle(q, 0.17, facecolor=ORANGE, edgecolor="none", zorder=2))
        gax.set_xlim(-0.3, 2.3); gax.set_ylim(-0.3, 1.3); gax.set_aspect("equal"); gax.axis("off")


def fig_graph(P, ctrl, PI, csd):
    gt = {t: P[f"{t}__gt"] for t in TASKS}
    pr = {t: merge_views(P, PI, t) for t in TASKS}
    H, off = 7.25, 0.95    # figure height (in); the CSD row of panel (a) shifts everything else down by `off`
    csd_row(fig := plt.figure(figsize=(COL_W, H)), H, 0.18, COL_W, csd)
    fig.text(0.0, 1.0, "(a)", va="top")
    table_panel(fig, [0.0, 1 - (off + 1.4) / H, 1.0, 1.4 / H], P, ctrl, PI)
    fig.text(0.0, 1 - off / H, "(b)", va="top")
    gs = fig.add_gridspec(3, 2, left=0, right=1, top=1 - (off + 1.46 + 0.2) / H, bottom=0.457 / H,
                          hspace=0.2, wspace=0.05)
    rel = lambda y, p: 100 * float(np.nanmedian(np.abs(p - y) / np.abs(y)))   # median relative error, %
    tasks = ("alpha", "tc_meV", "E_c")
    allv = [_metric(gt[t], pr[t], i, j, t, rel) for t in tasks for i, j in PRED_PAIRS
            if not (t == "tc_meV" and (i, j) == (I_GATES[0], I_GATES[2]))] + \
           [_metric(gt[t], pr[t], i, i, t, rel) for t in tasks if t != "tc_meV" for i in range(N)]
    rnorm = Normalize(0, float(np.ceil(max(allv))))
    for r, t in enumerate(tasks):
        ax = fig.add_subplot(gs[r, 0])
        metric_panel(ax, gt[t], pr[t], t, f"({'cde'[r]}) median rel. error of {TASK_TEX[t]} (%)", rel, RMSE_CMAP,
                     rnorm, lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}")
        ax2 = fig.add_subplot(gs[r, 1])
        metric_panel(ax2, gt[t], pr[t], t, f"$R^2$ of {TASK_TEX[t]}", r2, R2_CMAP, R2N,
                     lambda v: f"{v:.2f}", clip_low=0.0)
    for k, (cmap, norm, lab) in enumerate(((RMSE_CMAP, rnorm, "median relative error (%)"), (R2_CMAP, R2N, "$R^2$"))):
        pos = gs[2, k].get_position(fig)
        cax = fig.add_axes([pos.x0 + 0.15 * pos.width, 0.305 / H, 0.7 * pos.width, 0.09 / H])
        cb = fig.colorbar(ScalarMappable(norm, cmap), cax=cax, orientation="horizontal")
        cb.set_label(lab, labelpad=1)
        cb.ax.tick_params(length=2); cb.outline.set_linewidth(0.4)
    return fig


def sketch(ax, g, color=ORANGE, kind="L"):
    """Three highlighted dots of the 5-dot device (g = dot indices in slot order); g=None draws the 3L control."""
    ax.cla()
    if g is None:
        P = np.array([[0, 0], [0, 1], [1, 0]], float)
        pts = np.array([[0, 0], [0, 1], [1, 0]], float)
    else:
        P = POS[list(g)]
        pts = POS
    for p in pts:
        ax.add_patch(Circle(p, 0.2, facecolor=GRID, edgecolor="none"))
    order = (0, 1, 2) if kind == "I" else (1, 0, 2)    # draw the L through its corner, the I along its row
    ax.plot(*zip(*P[list(order)]), color=color, lw=1.4, zorder=1)
    for k, p in enumerate(P):
        ax.add_patch(Circle(p, 0.2, facecolor=color if k == 0 else "white", edgecolor=color, lw=1.0, zorder=2))
    ax.set_xlim(-0.4, 2.4); ax.set_ylim(-0.4, 1.4); ax.set_aspect("equal"); ax.axis("off")


def _gen_i_path(data_dir):
    """Prefer ``gen_I_4il_n*.npz`` whose device count matches ``predictions.npz``."""
    pred = os.path.join(data_dir, "predictions.npz")
    n = int(np.load(pred)["E_c__gt"].shape[0]) if os.path.isfile(pred) else None
    cands = sorted(glob.glob(os.path.join(data_dir, "gen_I_4il_n*.npz")))
    if not cands:
        raise FileNotFoundError(f"no gen_I_4il_n*.npz in {data_dir}")
    if n is not None:
        for path in cands:
            with np.load(path) as f:
                if int(f["I__gt_E_c"].shape[0]) == n:
                    return path
    return cands[-1]


def compute(out_dir: str, n: int | None = None, batch: int = 100,
           ctrl: str | None = None, csd_device: int = 12, seed: int = 42) -> str:
    """Fig. 4 / share_fig4 protocol: QuDSeT-4IL on every L and the I of the 9-cut 5H set.

    ``n=None`` uses every five-dot device. Panel-(a) CSDs come from ``csd_device``.
    """
    n_qubit = len(POSITIONS_5H)
    sensor = n_qubit
    model = SubsystemPredictor(runs_by_seed(RUN_4IL)[seed], "cpu")

    out = {f"{t}__gt": [] for t in TASKS}
    for name in LS:
        for t in TASKS:
            out[f"{t}__{name}"] = []
    i_out = {f"I__gt_{t}": [] for t in TASKS}
    i_out.update({f"I__pred_{t}": [] for t in TASKS})
    csd = None

    with h5py.File(DATA_5H, "r") as f:
        root = f[next(iter(f.keys()))]
        names = h5_device_names(root, n)
        print(f"fig 4: {len(names)} five-dot devices from {DATA_5H} (4IL seed {seed})")
        csd_i = min(csd_device, len(names) - 1)
        csd = add_transposed(read_h5_device(root[names[csd_i]]))
        for start in range(0, len(names), batch):
            chunk = [add_transposed(read_h5_device(root[nm])) for nm in names[start:start + batch]]
            for t in TASKS:
                out[f"{t}__gt"].append(np.stack([d[t][0][:n_qubit, :n_qubit] for d in chunk]))
            for name, gates in LS.items():
                subs, _ = zip(*[select_subsystem(d, gates, sensor) for d in chunk])
                pr = model.predict(list(subs))
                for t in TASKS:
                    out[f"{t}__{name}"].append(np.stack([x[t] for x in pr]))
            subs_i, gts_i = zip(*[select_subsystem(d, (0, 1, 2), sensor) for d in chunk])
            pr_i = model.predict(list(subs_i))
            for t in TASKS:
                i_out[f"I__gt_{t}"].append(np.stack([g[t] for g in gts_i]))
                i_out[f"I__pred_{t}"].append(np.stack([x[t] for x in pr_i]))
            print(f"fig 4 five-dot {min(start + batch, len(names))}/{len(names)}")

    for k in list(out):
        out[k] = np.concatenate(out[k])
    for k in list(i_out):
        i_out[k] = np.concatenate(i_out[k])

    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "predictions.npz"), **out)
    np.savez(os.path.join(out_dir, f"gen_I_4il_n{len(names)}.npz"), **i_out)
    np.savez(os.path.join(out_dir, "csd.npz"), signal_raw=csd["signal_raw"], cuts=csd["cuts"])

    # In-distribution control: 4IL on every non-empty cut subset of the 3-dot set.
    if ctrl is None:
        if not os.path.isfile(DATA_4IL_CTRL):
            raise FileNotFoundError(
                f"missing {DATA_4IL_CTRL}: Fig. 4's control is the 3-dot set generated with the "
                "4IL config (Table I); it is not substituted with a different dataset."
            )
        ctrl = DATA_4IL_CTRL
    if os.path.isdir(ctrl):
        ctrl_paths = datapoints(ctrl, None)
        csubs, cgts = zip(*[select_subsystem(load_npz(p), (0, 1, 2), 3) for p in ctrl_paths])
        print(f"fig 4 control: {len(ctrl_paths)} three-dot devices from {ctrl}")
    else:
        with h5py.File(ctrl, "r") as f:
            root = f[next(iter(f.keys()))]
            ctrl_loaded = [select_subsystem(read_h5_device(root[nm]), (0, 1, 2), 3)
                           for nm in h5_device_names(root, None)]
        csubs, cgts = zip(*ctrl_loaded)
        print(f"fig 4 control: {len(ctrl_loaded)} three-dot devices from {ctrl}")

    subsets = [s for k in (1, 2, 3) for s in itertools.combinations(range(3), k)]
    ctrl_out = {f"gt_{t}": np.stack([g[t] for g in cgts]) for t in TASKS}
    for s in subsets:
        pr = model.predict([take_cuts(x, s) for x in csubs])
        key = "".join(map(str, s))
        for t in TASKS:
            ctrl_out[f"pred_{t}__{key}"] = np.stack([x[t] for x in pr])
    np.savez(os.path.join(out_dir, "3l_subsets_4il.npz"),
             subsets=np.array(["".join(map(str, s)) for s in subsets]), **ctrl_out)
    return out_dir


def draw(out_dir: str):
    P = np.load(os.path.join(out_dir, "predictions.npz"))
    ctrl = np.load(os.path.join(out_dir, "3l_subsets_4il.npz"))
    PI = np.load(_gen_i_path(out_dir))
    csd = np.load(os.path.join(out_dir, "csd.npz"))
    style()
    fig = fig_graph(P, ctrl, PI, csd)
    save(fig, out_dir)
    return fig


def main(out_dir=None, n: int | None = None, batch: int = 100, ctrl: str | None = None,
        csd_device: int = 12, seed: int = 42):
    out_dir = out_dir or paper_data("fig04_gen")
    compute(out_dir, n=n, batch=batch, ctrl=ctrl, csd_device=csd_device, seed=seed)
    return draw(out_dir)


if __name__ == "__main__":
    main()
