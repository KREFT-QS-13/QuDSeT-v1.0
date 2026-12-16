"""Fig. 9: one CSD at increasing noise, and line visibility versus noise scale.

    python -m src.figures.fig09_noise

No model. The same devices are re-simulated with the 70-3L-N2-S1 noise
amplitudes (fast and slow charge noise 1 µeV, sensor noise 1e-5) multiplied
by λ. λ = 1 is the N2 level; λ = 2 is the N1 amplitude. Line visibility is the
normalized cross-correlation of gradient magnitudes against the noiseless CSD.
"""
from __future__ import annotations

import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_gradient_magnitude

from src.reporting.style import BLUE, COL_W, INK2, MUTED, paper_data, save, style

LAMBDAS = (0.0, 0.5, 1.0, 2.0, 4.0)
BASE_NOISE = {"fast_noise": 1e-6, "slow_noise": 1e-6, "signal_noise": 1e-5}
LABEL = {0.0: "N0 (none)", 1.0: "N2", 2.0: "N1 ampl."}
SHOW = (0, 2, 3, 4)   # λ = 0, 1, 2, 4
DEFAULT_CONFIG = os.path.join("configs", "data_generation", "70-3L-N0-S1.json")
DEFAULT_CACHE_H5 = os.path.join("datasets", "70-3L-N0-S1__1", "cached.h5")
N_TRAIN_POOL = 40000
CACHE = os.path.join(paper_data("fig09_noise"), "noise.npz")


def ncc(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _one(args):
    import src.utilities.csd_reconstruction as cr
    data, seed, config_path, tag = args
    np.random.seed(seed)
    d = data if isinstance(data, dict) else dict(np.load(data))
    cfg0 = json.load(open(config_path))
    out = {}
    for lam in LAMBDAS:
        cfg = copy.deepcopy(cfg0)
        cfg["qdarts"]["noise_amplitude"] = {k: (lam * v if lam > 0 else 0.0) for k, v in BASE_NOISE.items()}
        out[lam] = np.stack(cr.simulate_csds(d["C_tilde_DD"][0], d["C_DG"][0], d["tc_meV"][0], cfg, d))
    g0 = [gaussian_gradient_magnitude(x.astype(float), 1.0) for x in out[0.0]]
    vis = {lam: [ncc(g0[c], gaussian_gradient_magnitude(out[lam][c].astype(float), 1.0)) for c in range(3)]
           for lam in LAMBDAS}
    return tag, out, vis


def _devices(h5=DEFAULT_CACHE_H5, n=6):
    """``n`` held-out devices (never in any seed's training pool) from the N0 corpus cache."""
    import h5py
    from src.reporting.datasets import held_out_cache_ids, load_cache_device
    ids = held_out_cache_ids(h5, n, N_TRAIN_POOL)
    with h5py.File(h5, "r") as f:
        return [(load_cache_device(f[f"datapoint_{int(i)}"]), f"cache:{int(i)}") for i in ids]


def compute(h5=DEFAULT_CACHE_H5, config=DEFAULT_CONFIG, n=6, workers=1, cache=CACHE):
    """Re-simulate ``n`` devices at each λ and write ``noise.npz``."""
    devices = _devices(h5, n)
    jobs = [(d, 1000 + k, config, tag) for k, (d, tag) in enumerate(devices)]
    if workers <= 1:
        res = [_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_one, jobs))
    vis = np.array([[r[2][lam] for lam in LAMBDAS] for r in res])
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, lambdas=np.array(LAMBDAS), vis=vis,
             panel=np.stack([res[0][1][lam] for lam in LAMBDAS]),
             panel_device=res[0][0])
    print("visibility mean per lambda:", np.round(vis.mean(axis=(0, 2)), 3))
    print("wrote", cache)
    return cache


def load(cache=CACHE):
    if not os.path.exists(cache):
        compute(cache=cache)
    return np.load(cache)


def main(cache=CACHE, out_dir=None):
    d = load(cache)
    lams, vis, panel = d["lambdas"], d["vis"], d["panel"]
    style()
    fig = plt.figure(figsize=(COL_W, 2.45))
    gs = fig.add_gridspec(2, len(SHOW), height_ratios=[1, 1.05], hspace=0.55, wspace=0.05)
    for c, k in enumerate(SHOW):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(panel[k, 0], cmap="gray", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        lam = float(lams[k])
        ax.set_title(f"$\\lambda$={lam:g}" + (f"\n{LABEL[lam]}" if lam in LABEL else "\n "), pad=2)
    ax = fig.add_subplot(gs[1, :])
    per_dev = vis.mean(axis=2)
    for row in per_dev:
        ax.plot(lams, row, color=MUTED, lw=0.6, alpha=0.6, zorder=1)
    m, s = per_dev.mean(0), per_dev.std(0)
    ax.fill_between(lams, m - s, m + s, color=BLUE, alpha=0.15, lw=0)
    ax.plot(lams, m, "-o", color=BLUE, ms=3.5, zorder=3, label=f"mean, {len(per_dev)} devices")
    for lam, name in LABEL.items():
        if lam > 0:
            ax.axvline(lam, color=MUTED, lw=0.5, ls=":")
            ax.text(lam, 1.04, name, ha="center", va="bottom", color=INK2)
    ax.set_xlabel(r"noise scale $\lambda$  (fast, slow: $\lambda\,\mu$eV; sensor: $\lambda\cdot 10^{-5}$)")
    ax.set_ylabel("line visibility\n(gradient NCC)")
    ax.set_ylim(0, 1.18)
    # Lower-left is empty once the visibility curve has dropped; keeps clear of the N1 marker.
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.02), frameon=False, borderaxespad=0, handlelength=1.2)
    if out_dir:
        save(fig, out_dir, "fig09")
    return fig


if __name__ == "__main__":
    compute()
    main(out_dir=paper_data("fig09_noise"))
