"""Fig. 8: training-set distributions of the L configuration (parameters only).

    python -m src.figures.fig08_dataset

(a) sampled dot positions around the 70 nm L; (b, c) inter-dot and dot-sensor
distances; (d, e) own-gate and mutual capacitances; (f-j) the three targets;
(k-m) the scan-window sampler (diamonds, resolution, first-transition position).
Reads parameters from the cached training set, not the CSD images.
"""
from __future__ import annotations

import glob
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np

from src.reporting.style import AQUA, BLUE, INK2, MAGENTA, ORANGE, PAGE_W, paper_data, save, style
from src.utilities.utils import sample_n_diamonds_factor, sample_resolution

NN, NNN = BLUE, ORANGE
PAIRS = {"cv": (0, 1), "ch": (0, 2), "vh": (1, 2)}
LABEL = ["c", "v", "h", "S"]
KEYS = ("geometry", "C_DG", "C_tilde_DD", "tc_meV", "alpha", "E_c")
DEFAULT_H5 = os.path.join("datasets", "70-3L-N0-S1__1", "cached.h5")
N_DEVICES = 45000


def _stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in KEYS}


def load_parameters(path=None, n=N_DEVICES):
    """First ``n`` devices: geometry, capacitances and the three targets.

    ``path`` is a ``cached.h5`` (one group per datapoint) or a directory of
    ``datapoint_*/data.npz``.
    """
    path = path or DEFAULT_H5
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "datapoint_*", "data.npz")))[:n]
        rows = []
        for p in files:
            with np.load(p) as d:
                rows.append({k: d[k][0] for k in KEYS})
        if not rows:
            raise FileNotFoundError(f"no datapoint_*/data.npz under {path}")
        return _stack(rows)
    rows = []
    with h5py.File(path, "r") as f:
        for i in range(n):
            g = f[f"datapoint_{i}"]
            rows.append({k: g[k][0] for k in KEYS})
    return _stack(rows)


def hist(ax, series, bins=40, xlabel="", log=False):
    """Overlaid density histograms. ``series`` is (values, colour, label)."""
    allv = np.concatenate([np.asarray(v, float).ravel() for v, _, _ in series])
    if log:
        allv = allv[allv > 0]
        edges = np.geomspace(allv.min(), allv.max(), bins + 1)
        ax.set_xscale("log")
    else:
        edges = np.linspace(allv.min(), allv.max(), bins + 1)
    for v, c, lab in series:
        ax.hist(np.asarray(v, float).ravel(), bins=edges, density=True, color=c, alpha=0.6, lw=0,
                label=lab or None)
    ax.set_xlabel(xlabel)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    if any(lab for _, _, lab in series):
        ax.legend(loc="upper right", handlelength=1, borderaxespad=0.1)


def scan_window(n, seed=0):
    """Draws from the generator: log-uniform diamonds and resolution, then uniform f_i."""
    state = np.random.get_state()
    np.random.seed(seed)
    diamonds = np.array([sample_n_diamonds_factor([2.5, 5.0]) for _ in range(n)])
    resolution = np.array([sample_resolution([128, 200]) for _ in range(n)])
    first = np.random.uniform(0.3, 0.7, n)
    np.random.set_state(state)
    return diamonds, resolution, first


def main(path=None, n=N_DEVICES, n_window=20000, out_dir=None, seed=0):
    style()
    D = load_parameters(path, n)
    n = len(D["geometry"])
    nm = 1e9
    geo = D["geometry"] * nm
    dist = {k: np.linalg.norm(geo[:, i] - geo[:, j], axis=-1) for k, (i, j) in PAIRS.items()}
    dist["cS"] = np.linalg.norm(geo[:, 0] - geo[:, 3], axis=-1)

    fig = plt.figure(figsize=(PAGE_W, 6.6))
    gs = fig.add_gridspec(4, 4, hspace=0.95, wspace=0.25)

    ax = fig.add_subplot(gs[0:2, 0:2])
    rel = geo - geo[:, :1].mean(axis=0)[None, :, :]
    cols = [INK2, NN, NN, MAGENTA]
    for k in range(4):
        ax.scatter(rel[:, k, 0], rel[:, k, 1], s=1.5, color=cols[k], alpha=0.25, lw=0, rasterized=True)
        mu = rel[:, k].mean(axis=0)
        ax.annotate(LABEL[k], mu, ha="center", va="center", fontsize=9, color="k",
                    bbox=dict(boxstyle="circle,pad=0.15", fc="w", ec=cols[k], lw=0.8))
    for i, j in ((0, 1), (0, 2), (0, 3)):
        ax.plot(*zip(rel[:, i].mean(0), rel[:, j].mean(0)), color=INK2, lw=0.5, zorder=0)
    ax.plot(*zip(rel[:, 1].mean(0), rel[:, 2].mean(0)), color=INK2, lw=0.5, ls="--", zorder=0)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (nm)")
    ax.set_ylabel("$y$ (nm)")
    ax.set_title("(a) sampled dot positions", loc="left")

    ax = fig.add_subplot(gs[0, 2])
    hist(ax, [(np.concatenate([dist["cv"], dist["ch"]]), NN, "nn"), (dist["vh"], NNN, "nnn")],
         xlabel="$d_{ij}$ (nm)")
    ax.set_title("(b)", loc="left")
    ax = fig.add_subplot(gs[0, 3])
    hist(ax, [(dist["cS"], MAGENTA, "")], xlabel="$d_{cS}$ (nm)")
    ax.set_title("(c)", loc="left")

    aF = 1e18
    CDG, CDD = D["C_DG"] * aF, D["C_tilde_DD"] * aF
    ax = fig.add_subplot(gs[1, 2])
    hist(ax, [(CDG[:, i, i], c, lab) for i, c, lab in ((0, INK2, "c"), (1, NN, "v"), (2, AQUA, "h"))],
         xlabel=r"own-gate $C_{DG}^{ii}$ (aF)")
    ax.set_title("(d)", loc="left")
    ax = fig.add_subplot(gs[1, 3])
    hist(ax, [(np.concatenate([CDD[:, 0, 1], CDD[:, 0, 2]]), NN, "nn"), (CDD[:, 1, 2], NNN, "nnn")],
         xlabel=r"mutual $C_m^{ij}$ (aF)")
    ax.set_title("(e)", loc="left")

    Ec, al, tc = D["E_c"], D["alpha"], D["tc_meV"] * 1e3
    ax = fig.add_subplot(gs[2, 0])
    hist(ax, [(Ec[:, i, i], c, lab) for i, c, lab in ((0, INK2, "c"), (1, NN, "v"), (2, AQUA, "h"))],
         xlabel=r"$E_{c,ii}$ (meV)")
    ax.set_title("(f)", loc="left")
    ax = fig.add_subplot(gs[2, 1])
    hist(ax, [(np.concatenate([Ec[:, 0, 1], Ec[:, 0, 2]]), NN, "nn"), (Ec[:, 1, 2], NNN, "nnn")],
         xlabel=r"$E_{c,ij}$, $i\neq j$ (meV)")
    ax.set_title("(g)", loc="left")
    ax = fig.add_subplot(gs[2, 2])
    hist(ax, [(al[:, i, i], c, lab) for i, c, lab in ((0, INK2, "c"), (1, NN, "v"), (2, AQUA, "h"))],
         xlabel=r"$\alpha_{ii}$")
    ax.set_title("(h)", loc="left")
    ax = fig.add_subplot(gs[2, 3])
    nn_a = np.concatenate([al[:, 0, 1], al[:, 1, 0], al[:, 0, 2], al[:, 2, 0]])
    nnn_a = np.concatenate([al[:, 1, 2], al[:, 2, 1]])
    hist(ax, [(nn_a, NN, "nn"), (nnn_a, NNN, "nnn")], xlabel=r"$\alpha_{ij}$, $i\neq j$", log=True)
    ax.set_title("(i)", loc="left")

    ax = fig.add_subplot(gs[3, 0])
    hist(ax, [(np.concatenate([tc[:, 0, 1], tc[:, 0, 2]]), NN, "nn"), (tc[:, 1, 2], NNN, "nnn")],
         xlabel=r"$t_c$ ($\mu$eV)", log=True)
    ax.set_title("(j)", loc="left")

    diamonds, resolution, first = scan_window(n_window, seed=seed)
    ax = fig.add_subplot(gs[3, 1])
    hist(ax, [(diamonds, BLUE, "")], xlabel=r"window $n_{\diamond}$ (diamonds)", bins=30)
    ax.set_title("(k)", loc="left")
    ax = fig.add_subplot(gs[3, 2])
    ax.hist(resolution, bins=np.arange(127.5, 202.5, 2), density=True, color=BLUE, alpha=0.6, lw=0)
    ax.set_xlabel("resolution (px)")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("(l)", loc="left")
    ax = fig.add_subplot(gs[3, 3])
    hist(ax, [(first, BLUE, "")], xlabel=r"first-transition position $f_i$", bins=30)
    ax.set_title("(m)", loc="left")

    # fig.suptitle(f"L configuration, {n} devices", y=1.01)
    if out_dir:
        save(fig, out_dir, "fig08")
    return fig


if __name__ == "__main__":
    main(out_dir=paper_data("fig08_dataset"))
