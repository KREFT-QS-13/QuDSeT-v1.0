"""Fig. 7: CSD on physical gates vs virtual gates (predicted / true alpha), and residual line tilt.

    python -m src.figures.fig07_virt

Devices: ``datasets/70-3L-N0-S1-mr-test-1k``, the held-out set the paper figure
was drawn from. Lever arms are predicted with QuDSeT-3L. Seed 42 is the run
that produced the published panels. The four examples are chosen from the top
30% by mutual-over-onsite charging energy: largest |t_c|, most transition
lines, fewest lines, and largest predicted c–v tilt. Panel CSDs are QDarts
re-scans along the physical and predicted-virtual axes.
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

import src.utilities.utils as u
from src.reporting.checkpoints import runs_by_seed
from src.reporting.datasets import datapoints
from src.reporting.patches import SubsystemPredictor, load_npz, select_subsystem
from src.reporting.simulate import scan, tilts, virtual_axes
from src.reporting.style import BLUE, COL_W, MUTED, paper_data, save, style

RUN_3L = "qudset_weights/70-3L-N0-S1/QDST-70-3L-N0-S1_seed*"
DATA_3L = os.path.join("datasets", "70-3L-N0-S1-mr-test-1k")
CONFIG_3L = os.path.join(DATA_3L, "config.json")
N_PAPER_TEST = 1000

# One device per category, in panel order.
CATEGORIES = ("large $t_c$", "many lines", "few lines", "hard")


def line_density(img: np.ndarray) -> float:
    """Fraction of pixels on a transition: gradient magnitude above 3x its median."""
    gy, gx = np.gradient(np.asarray(img, float))
    g = np.hypot(gx, gy)
    return float((g > 3 * np.median(g) + 1e-9).mean())


def pick_panels(density, tc, cm, tilt, top: float = 0.3) -> list[int]:
    """One device per category, all from the top ``top`` fraction by mutual charging energy ``cm``.

    Order: largest |t_c|, most transition lines, fewest lines, largest predicted tilt.
    A device already chosen is skipped, so the four panels are distinct.
    """
    pool = np.where(cm >= np.quantile(cm, 1 - top))[0]
    sel = []
    for score in (tc, density, -density, tilt):
        order = pool[np.argsort(-score[pool])]
        sel.append(int(next(i for i in order if i not in sel)))
    return sel


def compute(out_dir: str, n: int | None = N_PAPER_TEST, config: str = CONFIG_3L, seed: int = 42,
           data: str = DATA_3L) -> str:
    """Residual tilt from predicted lever arms, and the four category CSD scans (QDarts)."""
    paths = datapoints(data, n)
    if not paths:
        raise FileNotFoundError(f"no datapoint_*/data.npz under {data}")
    devices = [load_npz(p) for p in paths]
    loaded = [select_subsystem(d, (0, 1, 2), 3) for d in devices]
    subs, gts = zip(*loaded)
    true = np.stack([g["alpha"] for g in gts])
    run = runs_by_seed(RUN_3L)[seed]
    hat = np.stack([x["alpha"] for x in SubsystemPredictor(run, "cpu").predict(list(subs))])
    print(f"fig 7: predicted alpha on {len(devices)} devices from {data}, seed {seed}")
    pairs = ((0, 1), (0, 2), (1, 2))
    rows = []
    for i in range(len(true)):
        mp, mg = virtual_axes(hat[i]), virtual_axes(true[i])
        eye = np.eye(3)
        for x, y in pairs:
            for ref, M in (("raw", eye), ("pred", mp), ("gt", mg)):
                tx, ty = tilts(true[i], M[:, x], M[:, y], x, y)
                rows.append({"device": i, "cut": f"{x}{y}", "ref": ref,
                             "tilt_x": float(tx), "tilt_y": float(ty)})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "virt_tilts.json"), "w") as fh:
        json.dump(rows, fh)

    # Gallery: c–v cut.
    density = np.array([
        line_density(u.prepare_model_images(d["signal_raw"]).numpy()[0, 0]) for d in devices
    ])
    tc = np.array([float(np.abs(g["tc_meV"]).max()) for g in gts])
    ec = np.stack([np.abs(g["E_c"]) for g in gts])
    cm = (ec * (1 - np.eye(3))).max(axis=(1, 2)) / np.diagonal(ec, axis1=1, axis2=2).mean(axis=1)
    tilt = np.zeros(len(devices))
    for q in rows:
        if q["ref"] == "pred" and q["cut"] == "01":
            tilt[q["device"]] = max(q["tilt_x"], q["tilt_y"])
    chosen = pick_panels(density, tc, cm, tilt)
    if not os.path.isfile(config):
        raise FileNotFoundError(f"missing generation config {config}")
    gen_cfg = json.load(open(config))
    panel = {"n": len(chosen), "cut": 0,
             "device": np.array([paths[i] for i in chosen]),
             "labels": np.array(CATEGORIES)}
    for c, i in enumerate(chosen):
        d = devices[i]
        ng = d["C_DG"].shape[-1]
        for ref, M in (("raw", np.eye(3)), ("pred", virtual_axes(hat[i]))):
            axes = np.zeros((2, ng))
            axes[0, :3], axes[1, :3] = M[:, 0], M[:, 1]
            panel[f"{ref}_{c}"] = scan(d, gen_cfg, axes, 0, compensate=False)
        print(f"fig 7 {CATEGORIES[c]:16s} {os.path.basename(os.path.dirname(paths[i]))}  "
              f"|tc| {tc[i] * 1e3:.0f} µeV  lines {density[i]:.3f}  tilt {tilt[i]:.1f}°")
    np.savez(os.path.join(out_dir, "virt_panel.npz"), **panel)
    return out_dir


def draw(out_dir: str):
    p = np.load(os.path.join(out_dir, "virt_panel.npz"))
    rows = json.load(open(os.path.join(out_dir, "virt_tilts.json")))
    style()
    n = int(p["n"])
    fig = plt.figure(figsize=(COL_W, 2.9))
    gs = fig.add_gridspec(3, n, height_ratios=[1, 1, 0.95], hspace=0.08, wspace=0.04)
    labels = {"raw": "original\n(physical)", "pred": "pred.\n(virtual)"}
    for r, k in enumerate(("raw", "pred")):
        for c in range(n):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(p[f"{k}_{c}"], cmap="gray", interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == 0:
                ax.set_ylabel(labels[k], linespacing=0.9)
            if r == 0:
                ax.set_title(p["labels"][c], pad=2)
    ax = fig.add_subplot(gs[2, :])
    bins = np.logspace(-2, 2, 33)
    for ref, color, label in (("raw", MUTED, "physical gates"), ("pred", BLUE, r"virtual (pred. $\alpha$)")):
        v = np.array([[q["tilt_x"], q["tilt_y"]] for q in rows if q["ref"] == ref]).ravel()
        v = np.clip(v, bins[0], None)
        ax.hist(v, bins=bins, color=color, alpha=0.85, label=f"{label} (median {np.median(v):.2g}$^\\circ$)",
                zorder=2, edgecolor="white", linewidth=0.4)
    ax.set_xscale("log")
    ax.set_xlabel(r"residual line tilt (deg)")
    ax.set_ylabel("lines")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.legend(loc="upper left", handlelength=1.0)
    ax.grid(axis="y", zorder=0)
    save(fig, out_dir)
    return fig


def main(out_dir=None, n: int | None = N_PAPER_TEST, config: str = CONFIG_3L, seed: int = 42,
        data: str = DATA_3L):
    out_dir = out_dir or paper_data("fig07_virt")
    compute(out_dir, n=n, config=config, seed=seed, data=data)
    return draw(out_dir)


if __name__ == "__main__":
    main()
