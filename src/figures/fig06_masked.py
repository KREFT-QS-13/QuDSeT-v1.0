"""Fig. 6: round trip from masked data, pooled R^2 table (full / noisy / masked)
+ per-device Hausdorff distance vs charging-voltage error.

    python -m src.figures.fig06_masked

``compute()`` predicts with the full-input and mask-trained models, re-simulates
the CSDs from the predicted parameters (same protocol as
the earlier masked-gallery worktree), and
scores pooled R^2 on the paper held-out sets. ``main()`` computes then draws.
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

import src.utilities.utils as u
from src.reporting.checkpoints import group_r2, runs_by_seed
from src.reporting.datasets import datapoints
from src.reporting.patches import SubsystemPredictor, load_npz, select_subsystem
from src.reporting.simulate import element_stack, panel_images, per_sample_r2, predict_resim_metrics
from src.reporting.style import (
    BLUE, COL_W, GRID, INK, ORANGE, R2_CMAP, TASKS, elements, paper_data, r2, save, style,
)
from src.utilities.csd_reconstruction import load_datapoint

RUN_3L = "qudset_weights/70-3L-N0-S1/QDST-70-3L-N0-S1_seed*"
RUN_N2 = "qudset_weights/70-3L-N2-S1/QDST-70-3L-N2-S1_seed*"
RUN_MASKED = "qudset_weights/70-3L-N0-S1_masked_3p/QDST-70-3L-N0-S1-mask-pts-3_seed*"
DATA_3L_ROUNDTRIP = os.path.join("datasets", "70-3L-N0-S1-mr-test")       # paper panels / scatters (50)
DATA_3L_TABLE = os.path.join("datasets", "70-3L-N0-S1-mr-test-1k")         # paper R^2 table (1000)
CONFIG_3L = os.path.join(DATA_3L_ROUNDTRIP, "config.json")
N_PAPER_TEST = 1000

# Pooled R^2 of these elements (nearest neighbour, then the rest) — the Fig. IV / VI table groups.
TABLE_GROUPS = (
    ("E_c", ((0, 1), (0, 2))),
    ("E_c", ((0, 0), (1, 1), (2, 2))),
    ("alpha", None),
    ("tc_meV", ((0, 1), (0, 2))),
    ("tc_meV", ((1, 2),)),
)

CUTS = ("c–v", "c–h", "v–h")
TAB_COLS = [r"$E_{c}^{\mathrm{nn}}$", r"$E_c$", r"$\alpha$", r"$t_c$", r"$t_c'$"]    # as the Fig. IV table
R2N = Normalize(0, 1)


def _group_r2_mats(gt: dict, pred: dict, groups=TABLE_GROUPS) -> list[float]:
    """Pooled R^2 of each ``(task, pairs)`` group; ``gt``/``pred`` are ``{task: (N, 3, 3)}``."""
    scores = []
    for task, pairs in groups:
        pairs = elements(task) if pairs is None else pairs
        scores.append(r2(
            np.concatenate([gt[task][:, i, j] for i, j in pairs]),
            np.concatenate([pred[task][:, i, j] for i, j in pairs]),
        ))
    return scores


def table(out_dir: str, data: str = DATA_3L_TABLE, n: int = N_PAPER_TEST) -> str:
    """Pooled R^2 of full / noisy / masked, mean over the three seeds.

    Full-input and masked rows are scored on ``datasets/70-3L-N0-S1-mr-test-1k`` (paper
    table). The noisy row keeps the whole 4,000-device N2 stored test split.
    """
    paths = datapoints(data, n)
    print(f"fig 6 table: {len(paths)} devices from {data}")
    loaded = [select_subsystem(load_npz(p), (0, 1, 2), 3) for p in paths]
    subs, gts = zip(*loaded)
    gt = {t: np.stack([g[t] for g in gts]) for t in TASKS}

    rows = {}
    for name, pattern in (("full input", RUN_3L), ("masked", RUN_MASKED)):
        per_seed = []
        for seed, run in sorted(runs_by_seed(pattern).items()):
            print(f"fig 6 table {name} seed {seed}: {len(subs)} devices")
            pr = SubsystemPredictor(run, "cpu").predict(list(subs))
            pred = {t: np.stack([x[t] for x in pr]) for t in TASKS}
            per_seed.append(_group_r2_mats(gt, pred))
        rows[name] = [float(x) for x in np.mean(per_seed, axis=0)]
        print(name, " ".join(f"{v:.3f}" for v in rows[name]), f"(n={len(subs)})")

    per_seed = [group_r2(path, TABLE_GROUPS, n=None) for path in runs_by_seed(RUN_N2).values()]
    rows["noisy"] = [float(x) for x in np.mean(per_seed, axis=0)]
    print("noisy", " ".join(f"{v:.3f}" for v in rows["noisy"]), "(n=all)")
    rows = {k: rows[k] for k in ("full input", "noisy", "masked")}

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "masked_table.json")
    with open(path, "w") as fh:
        json.dump(
            {
                "rows": rows,
                "n_test": len(subs),
                "n_noisy": "all 4000 of each N2 test split",
                "data": data,
            },
            fh, indent=2,
        )
    return path


def compute(out_dir: str, n: int = 50, data: str = DATA_3L_ROUNDTRIP,
            config: str = CONFIG_3L, seed: int = 42,
            table_data: str = DATA_3L_TABLE) -> str:
    """Predict, re-simulate, and score the full-input and mask-trained models.

    Devices are the first ``n`` of ``datasets/70-3L-N0-S1-mr-test`` (paper panels /
    scatters; the 50-device prefix of ``mr-test-1k``). The R^2 table is scored on
    ``table_data`` (``mr-test-1k``).
    """
    if not os.path.isdir(data):
        raise FileNotFoundError(
            f"missing device folder {data}: Fig. 6 needs existing datapoint_*/data.npz "
            "(paper set: datasets/70-3L-N0-S1-mr-test)."
        )
    paths = datapoints(data, n)
    print(f"fig 6: {len(paths)} devices from {data}")
    gen_cfg = json.load(open(config if os.path.isfile(config) else os.path.join(data, "config.json")))
    full_run = runs_by_seed(RUN_3L)[seed]
    mask_run = runs_by_seed(RUN_MASKED)[seed]
    blocks = {}
    for tag, run in (("full", full_run), ("masked", mask_run)):
        print(f"fig 6 {tag}: {len(paths)} devices")
        blocks[tag] = predict_resim_metrics(run, paths, gen_cfg, TASKS, device="cpu", edge_percentile=90.0)
    n_dots = 3
    out = {}
    for npz in paths:
        data_i = load_datapoint(npz)
        for t in TASKS:
            out.setdefault(f"gt_{t}", []).append(np.asarray(data_i[t][0], float)[:n_dots, :n_dots])
    for t in TASKS:
        out[f"gt_{t}"] = np.stack(out[f"gt_{t}"])
    for tag, block in blocks.items():
        for t in TASKS:
            out[f"{tag}_{t}"] = block[f"pred_{t}"]
            out[f"r2_{tag}_{t}"] = per_sample_r2(
                element_stack(out[f"gt_{t}"], t), element_stack(block[f"pred_{t}"], t),
            )
        out[f"ssim_{tag}"] = block["ssim"]
        out[f"hausdorff_{tag}"] = block["hausdorff"]
    gt, view, resim, mask_cfg = panel_images(
        mask_run, paths[0], gen_cfg, device="cpu",
        meta=blocks["masked"]["_meta"], packed=blocks["masked"]["_packed"],
    )
    resim_m = u.prepare_model_images(resim[None], img_size=gt.shape[-2:]).numpy()[:, 0]
    os.makedirs(out_dir, exist_ok=True)
    np.savez(
        os.path.join(out_dir, "masked_test.npz"),
        panel_gt=gt, panel_masked=view, panel_resim=resim_m,
        panel_device=paths[0], mask_cfg=json.dumps(mask_cfg) if not isinstance(mask_cfg, str) else mask_cfg,
        run_full=full_run, run_masked=mask_run, data=data, n_samples=len(paths),
        **out,
    )
    table(out_dir, data=table_data)
    return out_dir


def _sample_mean(per_cut: np.ndarray) -> np.ndarray:
    """(N, n_cuts) -> (N,) mean over cuts, keeping NaN/inf out of the average."""
    x = np.asarray(per_cut, float)
    out = np.full(x.shape[0], np.nan)
    for i, row in enumerate(x):
        finite = row[np.isfinite(row)]
        if finite.size:
            out[i] = finite.mean()
    return out


def _mask_step(mask_cfg) -> int | None:
    """Points-mask stride from stored cfg, else None."""
    if mask_cfg is None:
        return None
    if isinstance(mask_cfg, np.ndarray):
        mask_cfg = mask_cfg.item()
    if isinstance(mask_cfg, (bytes, np.bytes_)):
        mask_cfg = mask_cfg.decode()
    if isinstance(mask_cfg, str):
        try:
            mask_cfg = json.loads(mask_cfg)
        except json.JSONDecodeError:
            return None
    if not isinstance(mask_cfg, dict):
        return None
    if str(mask_cfg.get("type", "")).lower() == "points":
        nth = mask_cfg.get("nth", mask_cfg.get("reduce_factor"))
        return int(nth) if nth is not None else None
    return None


def draw_masked(ax, mk, step, vmin, vmax):
    """Kept pixels of a points mask as vector squares of exactly one pixel, removed pixels white: pixel-faithful and
    exact at any zoom, where a resampled raster of the stride-3 lattice aliases into an uneven pattern."""
    ys, xs = np.nonzero(np.isfinite(mk) & (np.arange(mk.shape[0])[:, None] % step == 0)
                        & (np.arange(mk.shape[1])[None, :] % step == 0))
    sq = PatchCollection([Rectangle((x - 0.5, y - 0.5), 1, 1) for x, y in zip(xs, ys)],
                         cmap="gray", clim=(vmin, vmax), edgecolors="none", linewidths=0)
    sq.set_array(mk[ys, xs])
    ax.add_collection(sq)
    ax.set_xlim(-0.5, mk.shape[1] - 0.5)
    ax.set_ylim(mk.shape[0] - 0.5, -0.5)
    ax.set_aspect("equal")


def draw_table(ax, rows):
    """Rows = models, columns = pooled R^2 per quantity (Fig. IV table style: R^2 shading, white text on dark cells)."""
    nr, nw, cw = len(rows), 1.0, 0.62
    W, H = nw + len(TAB_COLS) * cw, nr + 0.9
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    for k, h in enumerate(TAB_COLS):
        ax.text(nw + (k + 0.5) * cw, 0.45, h, ha="center", va="center")
    for r, (name, vals) in enumerate(rows.items()):
        y = r + 0.9
        ax.text(0.05, y + 0.5, name, ha="left", va="center", color=INK)
        for k, v in enumerate(vals):
            fc = R2_CMAP(R2N(max(v, 0.0)))
            ax.add_patch(plt.Rectangle((nw + k * cw + 0.02, y + 0.03), cw - 0.04, 0.94, fc=fc, ec="none"))
            ax.text(nw + (k + 0.5) * cw, y + 0.5, f"{v:.2f}", ha="center", va="center",
                    color="white" if np.mean(fc[:3]) < 0.55 else INK)


CUT_DOTS = ((0, 1), (0, 2), (1, 2))


def vc_error(d, tag):
    """(N, 3) relative error of the charging voltage E_c,ii / alpha_ii, averaged over the two dots of each cut."""
    v = lambda src: np.stack([d[f"{src}_E_c"][:, i, i] / d[f"{src}_alpha"][:, i, i] for i in range(3)], 1)
    err = np.abs(v(tag) / v("gt") - 1)
    return np.stack([err[:, list(c)].mean(1) for c in CUT_DOTS], 1)


def _per_dot_r2(gt: np.ndarray, pr: np.ndarray) -> list[float]:
    """One R^2 per diagonal index i, pooling over devices only."""
    return [r2(gt[:, i, i], pr[:, i, i]) for i in range(gt.shape[1])]


def _ratio_vc_r2(gt_ec, pr_ec, gt_al, pr_al) -> list[float]:
    """Per-dot R^2 of E_c,ii / alpha_ii"""
    return [
        r2(gt_ec[:, i, i] / gt_al[:, i, i], pr_ec[:, i, i] / pr_al[:, i, i])
        for i in range(gt_ec.shape[1])
    ]


def _ratio_alpha_r2(gt_al, pr_al) -> list[float]:
    """Per-dot R^2 of alpha_ij / alpha_ii over j≠i """
    n = gt_al.shape[1]
    out = []
    for i in range(n):
        y = np.concatenate([gt_al[:, i, j] / gt_al[:, i, i] for j in range(n) if j != i])
        p = np.concatenate([pr_al[:, i, j] / pr_al[:, i, i] for j in range(n) if j != i])
        out.append(r2(y, p))
    return out


def print_paragraph_metrics(d, rows: dict) -> None:
    """Compact scores tied to Fig. 6 panels / paper quantities (no prose dump)."""
    n = int(np.asarray(d["n_samples"]).item() if np.ndim(d["n_samples"]) == 0 else d["n_samples"])
    data = d["data"].item() if getattr(d["data"], "ndim", 1) == 0 else str(d["data"])

    gt_ec, pr_ec = d["gt_E_c"], d["masked_E_c"]
    gt_al, pr_al = d["gt_alpha"], d["masked_alpha"]
    ratio_vc = _ratio_vc_r2(gt_ec, pr_ec, gt_al, pr_al)
    ratio_al = _ratio_alpha_r2(gt_al, pr_al)
    ec_ii = _per_dot_r2(gt_ec, pr_ec)
    al_ii = _per_dot_r2(gt_al, pr_al)

    def _rng(vals):
        return f"{min(vals):.2f}–{max(vals):.2f}"

    print(f"fig 6c,d  ({n} devices, {data})")
    print(f"  R²  Ec,ii/αii     {_rng(ratio_vc)}   ({' '.join(f'{v:.3f}' for v in ratio_vc)})")
    print(f"  R²  αij/αii       {_rng(ratio_al)}   ({' '.join(f'{v:.3f}' for v in ratio_al)})")
    print(f"  R²  Ec,ii         {_rng(ec_ii)}   ({' '.join(f'{v:.3f}' for v in ec_ii)})")
    print(f"  R²  αii           {_rng(al_ii)}   ({' '.join(f'{v:.3f}' for v in al_ii)})")
    print(f"  med |Δ(Ec/α)|     {100 * np.median(vc_error(d, 'masked')):.1f}%  (scatter x, masked)")

    m = rows["masked"]
    print(f"fig 6b    masked row  Ec^nn={m[0]:.3f}  Ec={m[1]:.3f}  α={m[2]:.3f}  "
          f"tc={m[3]:.3f}  tc'={m[4]:.3f}")
    for tag in ("full", "masked"):
        ssim, hd = d[f"ssim_{tag}"], d[f"hausdorff_{tag}"]
        print(f"round-trip {tag:6s}  SSIM={np.nanmean(ssim):.3f} (med {np.nanmedian(ssim):.3f})  "
              f"HD={np.nanmean(hd):.2f}px (med {np.nanmedian(hd):.2f}px)  "
              f"|Δ(Ec/α)|={100 * np.median(vc_error(d, tag)):.1f}%")


def scatter(ax, d, metric, ylabel):
    """One point per cut: image metric vs charging-voltage error; diamonds: medians; Spearman rho per model."""
    for k, (tag, lab, color) in enumerate((("full", "full", BLUE), ("masked", "masked", ORANGE))):
        x = 100 * vc_error(d, tag).ravel()
        y = np.asarray(d[f"{metric}_{tag}"], float).ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        ax.scatter(x, y, s=5, color=color, alpha=0.55, lw=0, zorder=2)
        ax.scatter([np.median(x)], [np.median(y)], s=28, marker="D", color=color, ec="white", lw=0.6, zorder=3)
        ax.text(0.96, 0.97 - 0.12 * k, rf"{lab}: $\rho$ = {spearmanr(x, y)[0]:.2f}",
                transform=ax.transAxes, ha="right", va="top", color=color)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.3 * (hi - lo))                       # headroom for the rho labels in the upper right
    ax.set_xlabel(r"error of $E_{c,ii}/\alpha_{ii}$ (%)")
    ax.set_ylabel(ylabel)
    ax.grid(color=GRID, lw=0.5, zorder=0)
    ax.tick_params(length=2.5)


def draw(out_dir: str):
    path = os.path.join(out_dir, "masked_test.npz")
    d = np.load(path, allow_pickle=True)
    rows = json.load(open(os.path.join(out_dir, "masked_table.json")))["rows"]
    style()

    fig = plt.figure(figsize=(COL_W, 4.6))
    outer = fig.add_gridspec(3, 1, height_ratios=[2.5, 0.85, 1.0], hspace=0.2, left=0.08, right=0.98, top=0.97,
                             bottom=0.07)
    gs_img = outer[0].subgridspec(3, 3, hspace=0.06, wspace=-0.22)

    # --- (a) images: removed pixels white ----------------------------------------
    gt, mk = d["panel_gt"], d["panel_masked"]
    resim = d["panel_resim"]
    step = _mask_step(d["mask_cfg"] if "mask_cfg" in d.files else None)
    mid_title = f"masked input\n({100 / step**2:.0f}%)" if step else "model\ninput"
    row_labels = ("original", mid_title, "pred.\n(re-simulated)")
    lo, hi_img = float(np.nanmin(gt)), float(np.nanmax(gt))
    cmap = plt.get_cmap("gray").copy()

    for c in range(3):
        for r, img in enumerate((gt[c], mk[c], resim[c])):
            ax = fig.add_subplot(gs_img[r, c])
            if r == 1:
                draw_masked(ax, img, step, lo, hi_img)
            else:
                ax.imshow(img, cmap=cmap, interpolation="nearest", vmin=lo, vmax=hi_img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == 0:
                ax.set_ylabel(row_labels[r], linespacing=0.9)
            if r == 0:
                ax.set_title(CUTS[c], pad=2)

    # --- (b) pooled R^2 table ----------------------------------------------------
    draw_table(fig.add_subplot(outer[1]), rows)

    # --- (c), (d) image agreement vs charging-voltage error ---------------------------
    gs_sc = outer[2].subgridspec(1, 2, wspace=0.42)
    scatter(fig.add_subplot(gs_sc[0, 0]), d, "ssim", "SSIM")
    scatter(fig.add_subplot(gs_sc[0, 1]), d, "hausdorff", "Hausdorff (px)")

    for lab, x, y in (("(a)", outer[0], None), ("(b)", outer[1], None), ("(c)", gs_sc[0, 0], None),
                      ("(d)", gs_sc[0, 1], None)):
        pos = x.get_position(fig)
        up = lab in ("(c)", "(d)")                      # scatter panels: label above the axes, clear of the ticks
        fig.text(0.0 if lab != "(d)" else pos.x0 - 0.13, pos.y1 + (0.012 if up else 0), lab,
                 fontweight="bold", va="bottom" if up else "top", ha="left")

    save(fig, out_dir)
    print_paragraph_metrics(d, rows)
    return fig


def main(out_dir=None, n: int = 50, data: str = DATA_3L_ROUNDTRIP,
         config: str = CONFIG_3L, seed: int = 42, table_data: str = DATA_3L_TABLE):
    out_dir = out_dir or paper_data("fig06_masked")
    compute(out_dir, n=n, data=data, config=config, seed=seed, table_data=table_data)
    return draw(out_dir)


if __name__ == "__main__":
    main()
