"""
Characterize an ensemble of generated datapoints (no images needed).

Loads every datapoint_*/data.npz under a dataset folder and plots the
distributions of the physical parameters across the ensemble:

  fig 1: C_DD^diag, C_DD^non-diag, C_DG^diag, C_DG^non-diag
  fig 2: alpha_diag, alpha_non-diag, Ec_diag, Ec_non-diag
  fig 3: tc_nn, tc_nnn
  fig 4: t_c(i,j) vs C_DD(i,j) and C_DG(i,j) correlation scatter, per dot pair

Usage:
    python plot_ensemble_distributions.py datasets/N-4_S-1__1
    python plot_ensemble_distributions.py datasets/N-4_S-1__1 --ndots 4 --bins 60
"""
import argparse
import glob
import os

import numpy as np
import matplotlib.pyplot as plt


def _find_npz_files(dataset_dir: str):
    files = sorted(glob.glob(os.path.join(dataset_dir, "datapoint_*", "data.npz")))
    if not files:
        raise FileNotFoundError(f"No datapoint_*/data.npz found under {dataset_dir}")
    return files


def _diag(mat):
    """Diagonal entries of a square-ish (Nr, Nc) matrix (i == j)."""
    n = min(mat.shape)
    return np.array([mat[i, i] for i in range(n)])


def _offdiag(mat):
    """Off-diagonal entries (i != j) of a (Nr, Nc) matrix."""
    r, c = mat.shape
    return np.array([mat[i, j] for i in range(r) for j in range(c) if i != j])


def _classify_tc(tc, geometry):
    """
    Split off-diagonal tc entries into nearest-neighbour (nn) and
    next-nearest-neighbour (nnn) using the inter-dot geometric distances.

    A pair (i, j) with tc > 0 is nn if its distance is within 1.5x the
    smallest coupled-pair distance for that datapoint, else nnn.
    """
    nd = tc.shape[0]
    dist = np.linalg.norm(geometry[:, None, :] - geometry[None, :, :], axis=-1)
    pairs = [(i, j) for i in range(nd) for j in range(i + 1, nd) if tc[i, j] > 0]
    if not pairs:
        return np.array([]), np.array([])
    d1 = min(dist[i, j] for (i, j) in pairs)
    nn, nnn = [], []
    for (i, j) in pairs:
        (nn if dist[i, j] <= 1.5 * d1 else nnn).append(tc[i, j])
    return np.array(nn), np.array(nnn)


def _offdiag_pairs(mat):
    """(i, j) with i < j off-diagonal entries of a square-ish matrix, as a flat array."""
    n = min(mat.shape)
    return np.array([mat[i, j] for i in range(n) for j in range(i + 1, n)])


def collect(dataset_dir: str, ndots: int = None):
    """Load the ensemble and return a dict of stacked value arrays."""
    files = _find_npz_files(dataset_dir)
    acc = {k: [] for k in [
        "C_DD_diag", "C_DD_off", "C_DG_diag", "C_DG_off",
        "alpha_diag", "alpha_off", "Ec_diag", "Ec_off",
        "tc_nn", "tc_nnn",
        "pair_tc", "pair_C_DD", "pair_C_DG",
    ]}

    for f in files:
        d = np.load(f)
        C_DD = d["C_tilde_DD"][0]
        C_DG = d["C_DG"][0]
        alpha = d["alpha"][0]
        Ec = d["E_c"][0]
        tc = d["tc_meV"][0]
        geom = d["geometry"][0]

        # optionally restrict to the working-dot block (drop sensors)
        if ndots is not None:
            C_DD = C_DD[:ndots, :ndots]
            C_DG = C_DG[:ndots, :ndots]
            alpha = alpha[:ndots, :ndots]
            Ec = Ec[:ndots, :ndots]
            tc = tc[:ndots, :ndots]
            geom = geom[:ndots]

        acc["C_DD_diag"].append(_diag(C_DD))
        acc["C_DD_off"].append(_offdiag(C_DD))
        acc["C_DG_diag"].append(_diag(C_DG))
        acc["C_DG_off"].append(_offdiag(C_DG))
        acc["alpha_diag"].append(_diag(alpha))
        acc["alpha_off"].append(_offdiag(alpha))
        acc["Ec_diag"].append(_diag(Ec))
        acc["Ec_off"].append(_offdiag(Ec))
        nn, nnn = _classify_tc(tc, geom)
        acc["tc_nn"].append(nn)
        acc["tc_nnn"].append(nnn)

        # paired (i<j) entries, aligned index-by-index across tc / C_DD / C_DG
        acc["pair_tc"].append(_offdiag_pairs(tc))
        acc["pair_C_DD"].append(_offdiag_pairs(C_DD))
        acc["pair_C_DG"].append(_offdiag_pairs(C_DG))

    out = {k: (np.concatenate(v) if len(v) else np.array([])) for k, v in acc.items()}
    out["_n_datapoints"] = len(files)
    return out


def _hist(ax, data, title, xlabel, color, bins):
    data = np.asarray(data)
    data = data[np.isfinite(data)]
    if data.size == 0:
        ax.set_title(f"{title}\n(no data)")
        ax.set_xlabel(xlabel)
        return
    ax.hist(data, bins=bins, color=color, alpha=0.8, edgecolor="black", linewidth=0.3)
    ax.axvline(np.mean(data), color="black", ls="--", lw=1.0,
               label=f"mean={np.mean(data):.3g}\nstd={np.std(data):.3g}\nN={data.size}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.legend(fontsize=7, loc="best")


def _scatter_corr(ax, x, y, xlabel, ylabel, color):
    x = np.asarray(x)
    y = np.asarray(y)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 2:
        ax.set_title(f"{ylabel} vs {xlabel}\n(no data)")
        return
    r = np.corrcoef(x, y)[0, 1]
    ax.scatter(x, y, s=8, alpha=0.35, color=color, edgecolor="none")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs {xlabel}\n$r$={r:.3f}, N={x.size}")
    return r


def make_figures(stats: dict, bins: int, out_dir: str, dpi: int = 150):
    os.makedirs(out_dir, exist_ok=True)
    n = stats["_n_datapoints"]
    C = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]

    # fig 1: capacitances
    fig1, ax = plt.subplots(2, 2, figsize=(11, 8))
    _hist(ax[0, 0], stats["C_DD_diag"], r"$C_{DD}^{\mathrm{diag}}$", "capacitance", C[0], bins)
    _hist(ax[0, 1], stats["C_DD_off"], r"$C_{DD}^{\mathrm{off-diag}}$", "capacitance", C[1], bins)
    _hist(ax[1, 0], stats["C_DG_diag"], r"$C_{DG}^{\mathrm{diag}}$", "capacitance", C[2], bins)
    _hist(ax[1, 1], stats["C_DG_off"], r"$C_{DG}^{\mathrm{off-diag}}$", "capacitance", C[3], bins)
    fig1.suptitle(f"Capacitance distributions  (N={n} datapoints)", fontsize=13)
    fig1.tight_layout()
    p1 = os.path.join(out_dir, "fig1_capacitances.png")
    fig1.savefig(p1, dpi=dpi)

    # fig 2: lever arms + charging energies
    fig2, ax = plt.subplots(2, 2, figsize=(11, 8))
    _hist(ax[0, 0], stats["alpha_diag"], r"$\alpha^{\mathrm{diag}}$", "lever arm", C[0], bins)
    _hist(ax[0, 1], stats["alpha_off"], r"$\alpha^{\mathrm{off-diag}}$", "lever arm", C[1], bins)
    _hist(ax[1, 0], stats["Ec_diag"], r"$E_c^{\mathrm{diag}}$", "energy (meV)", C[2], bins)
    _hist(ax[1, 1], stats["Ec_off"], r"$E_c^{\mathrm{off-diag}}$", "energy (meV)", C[3], bins)
    fig2.suptitle(f"Lever-arm and charging-energy distributions  (N={n} datapoints)", fontsize=13)
    fig2.tight_layout()
    p2 = os.path.join(out_dir, "fig2_alpha_Ec.png")
    fig2.savefig(p2, dpi=dpi)

    # fig 3: tunnel couplings
    fig3, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    _hist(ax[0], stats["tc_nn"] * 1000, r"$t_c^{\mathrm{nn}}$", r"coupling ($\mu$eV)", C[4], bins)
    _hist(ax[1], stats["tc_nnn"] * 1000, r"$t_c^{\mathrm{nnn}}$", r"coupling ($\mu$eV)", C[5], bins)
    fig3.suptitle(f"Tunnel-coupling distributions  (N={n} datapoints)", fontsize=13)
    fig3.tight_layout()
    p3 = os.path.join(out_dir, "fig3_tc.png")
    fig3.savefig(p3, dpi=dpi)

    # fig 4: correlation of t_c(i,j) with C_DD(i,j) and C_DG(i,j), per off-diag pair
    fig4, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    _scatter_corr(ax[0], stats["pair_C_DD"], stats["pair_tc"] * 1000,
                  r"$C_{DD}(i,j)$", r"$t_c(i,j)$ ($\mu$eV)", C[0])
    _scatter_corr(ax[1], stats["pair_C_DG"], stats["pair_tc"] * 1000,
                  r"$C_{DG}(i,j)$", r"$t_c(i,j)$ ($\mu$eV)", C[1])
    fig4.suptitle(f"Tunnel coupling vs capacitance, per dot pair (i<j)  (N={n} datapoints)", fontsize=13)
    fig4.tight_layout()
    p4 = os.path.join(out_dir, "fig4_tc_vs_capacitance.png")
    fig4.savefig(p4, dpi=dpi)

    return [p1, p2, p3, p4]


def main():
    ap = argparse.ArgumentParser(description="Plot ensemble distributions of generated datapoints.")
    ap.add_argument("dataset_dir", type=str, help="Path to a generated dataset folder (contains datapoint_*/).")
    ap.add_argument("--ndots", type=int, default=None,
                    help="Restrict to the first Ndots working dots (drop sensors). Default: use all dots.")
    ap.add_argument("--bins", type=int, default=50, help="Number of histogram bins (default: 50).")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="Where to save figures (default: <dataset_dir>/ensemble_stats).")
    ap.add_argument("--show", action="store_true", help="Show figures interactively as well as saving.")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.dataset_dir, "ensemble_stats")
    stats = collect(args.dataset_dir, ndots=args.ndots)
    paths = make_figures(stats, bins=args.bins, out_dir=out_dir)

    print(f"Characterized {stats['_n_datapoints']} datapoints.")
    for p in paths:
        print(f"  saved: {p}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
