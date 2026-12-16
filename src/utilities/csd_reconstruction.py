"""Re-simulate CSDs from model predictions and compare them to stored signal_raw."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import r2_score

import src.utilities.model_utils as mu
import src.utilities.utils as u
from src.utilities.eval import load_model_from_run, load_run_metadata
from qdarts.experiment import Experiment
from qdarts.plotting import get_CSD_data


# ---------------------------------------------------------------------------
# Loading / prediction
# ---------------------------------------------------------------------------

def load_datapoint(npz_path: str) -> dict:
    """Load one datapoint npz (params + signal_raw + scan windows)."""
    with np.load(npz_path) as data:
        return {k: np.array(data[k], copy=True) for k in data.files}


def _unscale_flat(flat: np.ndarray, task: str, meta: dict) -> np.ndarray:
    if not meta["use_scaling"]:
        return flat
    if meta["stats_dict"] is None:
        raise ValueError(
            "use_scaling=True but stats_dict is missing; cannot unscale predictions."
        )
    stats = meta["stats_dict"]["outputs"][task]["train"]
    return u.robust_scaling_reverse(
        flat,
        {
            "median": np.asarray(stats["median"]),
            "iqr": np.asarray(stats["iqr"]),
        },
    )


def predict_datapoint(
    run_dir,
    npz_path,
    *,
    device=None,
    meta=None,
    packed=None,
    img_size=None,
    img_cut_mask=None,
):
    """Forward one datapoint; return physical-unit (n_dots, n_dots) matrices.

    Images use the training path: ``signal_raw`` → ``prepare_model_images``
    (+ optional ``img_cut_mask``). Predictions are un-scaled and ``tc_meV``
    has log1p undone.

    When the run was trained with ``model.4IL_divide``, delegates to
    ``predict_and_stitch_4il`` and returns the mean-stitched 4×4 matrices
    (entry (1,3) may be NaN by design).
    """
    meta = meta or load_run_metadata(run_dir)
    if meta["confs"].get("model", {}).get("4IL_divide"):
        result, packed = predict_and_stitch_4il(
            run_dir,
            npz_path,
            device=device,
            meta=meta,
            packed=packed,
            img_size=img_size,
            img_cut_mask=img_cut_mask,
        )
        return result["stitched"], packed

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_dots = int(meta["n_dots"])
    task_names = list(meta["task_names"])
    train_cfg = meta["confs"].get("train")

    if img_size is None:
        img_size = u.resolve_img_size_cfg(train_cfg)
    if img_cut_mask is None:
        img_cut_mask_cfg = u.resolve_img_cut_mask_cfg(train_cfg)
    else:
        img_cut_mask_cfg = u.resolve_img_cut_mask_cfg({"img_cut_mask": img_cut_mask})

    data = load_datapoint(npz_path)
    if u.SIGNAL_NPZ_KEY not in data:
        raise KeyError(
            f"{npz_path} has no {u.SIGNAL_NPZ_KEY!r}; "
            "model inputs require raw signal grids."
        )
    # Context only needs scan keys; signal_raw is ignored by create_context.
    no_offset = u.resolve_no_offset_cfg(meta["confs"].get("model"))
    size_inv = u.resolve_size_inv_cfg(meta["confs"].get("model"))
    context = u.create_context(
        {
            "v_offset": data["v_offset"],
            "x_voltage": data["x_voltage"],
            "y_voltage": data["y_voltage"],
            "cuts": data["cuts"],
        },
        no_offset=no_offset,
        size_inv=size_inv,
    )  # (1, B, C)

    num_cuts = 2 if meta["confs"].get("model", {}).get("blind_test", False) else None
    imgs = u.prepare_model_images(
        data[u.SIGNAL_NPZ_KEY],
        img_size=img_size,
        num_cuts=num_cuts,
    ).unsqueeze(0)  # (1, B, 1, H, W)
    if img_cut_mask_cfg is not None:
        imgs = u.apply_img_cut_mask(imgs, img_cut_mask_cfg)
    if num_cuts is not None:
        context = context[:, :num_cuts]

    packed = packed or load_model_from_run(
        run_dir,
        context_vector_size=int(context.shape[-1]),
        device=device,
        meta=meta,
    )
    model = packed["model"]

    node_coords = None
    if u.resolve_use_geometry_pe(meta["confs"].get("model")):
        node_coords = u.create_node_coords(data, n_dots).to(device)

    with torch.no_grad():
        preds = mu.run_model_forward(
            model,
            imgs.to(device),
            context.to(device),
            task_names,
            n_dots=n_dots,
            node_coords=node_coords,
        )

    out = {}
    for task in task_names:
        flat = _unscale_flat(preds[task].detach().cpu().numpy(), task, meta)
        out[task] = _flat_to_matrix(flat[0], task, n_dots)
    return out, packed


def predict_and_stitch_4il(
    run_dir,
    npz_path,
    *,
    device=None,
    meta=None,
    packed=None,
    img_size=None,
    img_cut_mask=None,
):
    """Carve L/I subsystems, predict 3×3 each, mean-stitch to 4×4.

    Returns
    -------
    result : dict with keys
        subsystems : {name: {task: (3,3)}}
        stitched : {task: (4,4)}  — (1,3)/(3,1) NaN by design
        counts : {task: (4,4) int fill counts}
        maps : {name: index tuple}
        metrics : {task: masked RMSE/MAE/R² vs truth} (when truth present)
    packed : model pack
    """
    from src.utilities.subsystems import (
        SUBSYSTEMS,
        carve_one,
        masked_metrics,
        stitch_mean,
    )

    meta = meta or load_run_metadata(run_dir)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task_names = list(meta["task_names"])
    train_cfg = meta["confs"].get("train")
    no_offset = u.resolve_no_offset_cfg(meta["confs"].get("model"))
    size_inv = u.resolve_size_inv_cfg(meta["confs"].get("model"))

    if img_size is None:
        img_size = u.resolve_img_size_cfg(train_cfg)
    if img_cut_mask is None:
        img_cut_mask_cfg = u.resolve_img_cut_mask_cfg(train_cfg)
    else:
        img_cut_mask_cfg = u.resolve_img_cut_mask_cfg({"img_cut_mask": img_cut_mask})

    data = load_datapoint(npz_path)
    if u.SIGNAL_NPZ_KEY not in data:
        raise KeyError(f"{npz_path} has no {u.SIGNAL_NPZ_KEY!r}")

    use_geometry_pe = u.resolve_use_geometry_pe(meta["confs"].get("model"))
    preds_3: dict = {}
    maps: dict = {}
    for name, dots in SUBSYSTEMS.items():
        carved = carve_one(data, dots)
        context = u.create_context(
            {k: carved[k] for k in ("v_offset", "x_voltage", "y_voltage", "cuts")},
            no_offset=no_offset,
            size_inv=size_inv,
        )
        imgs = u.prepare_model_images(
            carved[u.SIGNAL_NPZ_KEY], img_size=img_size,
        ).unsqueeze(0)
        if img_cut_mask_cfg is not None:
            imgs = u.apply_img_cut_mask(imgs, img_cut_mask_cfg)

        if packed is None:
            packed = load_model_from_run(
                run_dir,
                context_vector_size=int(context.shape[-1]),
                device=device,
                meta=meta,
            )
        model = packed["model"]

        node_coords = None
        if use_geometry_pe:
            node_coords = u.create_node_coords(carved, n_dots=3).to(device)

        with torch.no_grad():
            flat_pred = mu.run_model_forward(
                model, imgs.to(device), context.to(device), task_names, n_dots=3,
                node_coords=node_coords,
            )

        mats = {}
        for task in task_names:
            flat = _unscale_flat(flat_pred[task].detach().cpu().numpy(), task, meta)
            mats[task] = _flat_to_matrix(flat[0], task, 3)
        preds_3[name] = mats
        maps[name] = tuple(dots)

    stitched, counts = {}, {}
    for task in task_names:
        blocks = {name: preds_3[name][task] for name in preds_3}
        stitched[task], counts[task] = stitch_mean(blocks, maps, n_full=4)

    metrics = {}
    for task in task_names:
        if task not in data:
            continue
        truth = np.asarray(data[task], dtype=np.float64).squeeze()
        if truth.shape[0] > 4:
            truth = truth[:4, :4]
        metrics[task] = masked_metrics(stitched[task], truth, counts[task])

    return {
        "subsystems": preds_3,
        "stitched": stitched,
        "counts": counts,
        "maps": maps,
        "metrics": metrics,
    }, packed


def _flat_to_matrix(flat: np.ndarray, task: str, n: int) -> np.ndarray:
    """Inverse of create_outputs(): flat target vector → (n, n) matrix."""
    if task == "alpha":
        return np.asarray(flat, dtype=np.float64).reshape(n, n)

    m = np.zeros((n, n), dtype=np.float64)
    if task == "E_c":
        i, j = np.triu_indices(n, k=0)
        m[i, j] = flat
        return m + np.triu(m, k=1).T
    if task == "tc_meV":
        i, j = np.triu_indices(n, k=1)
        tc = np.expm1(flat)  # undo log1p
        tc[(tc < 0) & (np.abs(tc) < 1e-3)] = 0.0  # tiny negatives -> 0; QDarts takes log(tc)
        m[i, j] = tc
        return m + m.T
    raise ValueError(f"Unsupported task {task!r}")


# ---------------------------------------------------------------------------
# Physics: splice + invert to qdarts capacitances
# ---------------------------------------------------------------------------

def splice_predictions(pred: dict, truth: dict, n_dots: int) -> dict:
    """Overwrite the working-dot block; keep sensor rows/cols from truth.

    Stitched 4IL blocks must not contain NaN (fill (1,3) before CSD re-sim).
    """
    required = ("E_c", "alpha", "tc_meV")
    for k in required:
        if k not in truth:
            raise KeyError(f"Datapoint missing {k!r} needed for CSD reconstruction")
    full = {
        k: np.asarray(truth[k][0], dtype=np.float64).copy()
        for k in required
    }
    for task, block in pred.items():
        if task not in full:
            continue
        b = np.asarray(block, dtype=np.float64)
        if np.isnan(b).any():
            raise ValueError(
                f"{task}: prediction has NaN (likely unfilled (1,3) from 4IL stitch); "
                "impute before CSD reconstruction"
            )
        full[task][:n_dots, :n_dots] = b
    return full


def matrices_to_capacitances(E_c: np.ndarray, alpha: np.ndarray):
    """(E_c, alpha) → (C_tilde_DD, C_DG) in Farads / same units as generation."""
    C_DD_inv = np.asarray(E_c, dtype=np.float64) / u.E_CONV_FACTOR
    C_DD = np.linalg.inv(C_DD_inv)  # Maxwell matrix
    C_DG = C_DD @ np.asarray(alpha, dtype=np.float64)

    C_m = -C_DD.copy()
    np.fill_diagonal(C_m, 0.0)
    C_d0 = np.diag(C_DD) - C_DG.sum(axis=1) - C_m.sum(axis=1)

    C_tilde_DD = C_m.copy()
    np.fill_diagonal(C_tilde_DD, C_d0)

    if not np.all(np.diag(C_tilde_DD) > 0):
        raise ValueError(
            "Reconstructed C_tilde_DD has non-positive diagonal "
            "(predicted E_c/alpha likely unphysical)."
        )
    return C_tilde_DD, C_DG


# ---------------------------------------------------------------------------
# qdarts re-simulation (same convention as generate_datapoint)
# ---------------------------------------------------------------------------

def simulate_csds(
    C_tilde_DD,
    C_DG,
    tc_meV,
    gen_config,
    data,
    *,
    print_logs=False,
):
    """Re-run qdarts on the stored scan windows; return flipud float grids.

    Matches ``generate_datapoint``: sensor or pure CSD, then ``np.flipud`` so
    row 0 is the top of the scan (same as ``signal_raw``).
    """
    Nsensors = gen_config["system"]["Nsensors"]
    sensor_idx = gen_config["sensor_config"]["sensor_idx"]
    qd = gen_config["qdarts"]
    csd_cfg = gen_config.get("CSD_generation", {})
    use_sensor_signal = csd_cfg.get("use_sensor_signal", csd_cfg.get("use_sensor", True))
    if isinstance(use_sensor_signal, str):
        use_sensor_signal = use_sensor_signal.strip().lower() in ("1", "true", "yes")
    if Nsensors == 0:
        use_sensor_signal = False

    capacitance_config = {
        "C_DD": np.abs(C_tilde_DD) * 1e18,
        "C_Dg": np.abs(C_DG) * 1e18,
        "ks": None,
    }
    if Nsensors > 0:
        experiment = Experiment(
            capacitance_config,
            {
                "tunnel_couplings": np.asarray(tc_meV) * 1e-3,
                "temperature": qd["temperature"],
                "energy_range_factor": qd["energy_range_factor"],
            },
            {
                "sensor_dot_indices": [sensor_idx],
                "sensor_detunings": qd["sensor_detunings"],
                "noise_amplitude": qd["noise_amplitude"],
                "peak_width_multiplier": qd["peak_width_multiplier"],
            },
            print_logs=print_logs,
        )
    else:
        experiment = Experiment(capacitance_config, print_logs=print_logs)

    cap_sim = experiment.capacitance_sim
    hint = np.zeros(cap_sim.num_dots, dtype=int)
    if Nsensors > 0:
        hint[sensor_idx] = 5
    base_state = cap_sim.find_state_of_voltage(
        np.zeros(cap_sim.num_dots), state_hint=hint
    )
    if Nsensors > 0:
        base_state[sensor_idx] = 5

    v_offset = np.asarray(data["v_offset"][0], dtype=float)
    cuts_axes = np.asarray(data["cuts"][0], dtype=float)  # (Ncuts, 2, Ng)
    xv = np.asarray(data["x_voltage"][0])
    yv = np.asarray(data["y_voltage"][0])

    images = []
    for cut_idx, axes in enumerate(cuts_axes):
        x_voltages = np.linspace(xv[cut_idx, 0], xv[cut_idx, 1], int(xv[cut_idx, 2]))
        y_voltages = np.linspace(yv[cut_idx, 0], yv[cut_idx, 1], int(yv[cut_idx, 2]))

        if use_sensor_signal:
            _, _, _, _, sensor_values, _ = experiment.generate_CSD(
                plane_axes=axes,
                x_voltages=x_voltages,
                y_voltages=y_voltages,
                v_offset=v_offset,
                compute_polytopes=False,
                compensate_sensors=False,
                use_virtual_gates=False,
                use_sensor_signal=True,
            )
            csd = sensor_values[:, :, 0].T
        else:
            v_off, minV, maxV, res, _, _ = experiment.get_plot_args(
                x_voltages, y_voltages, axes, v_offset
            )
            _, CSD_data, _ = get_CSD_data(
                experiment.capacitance_sim,
                np.array(axes).T,
                v_off,
                minV,
                maxV,
                res,
                base_state,
            )
            csd = CSD_data.T

        # Same orientation as stored signal_raw
        images.append(np.flipud(np.asarray(csd, dtype=np.float32)))
    return images


# ---------------------------------------------------------------------------
# Metrics: pixel-level + geometry (transition edges)
# ---------------------------------------------------------------------------

def rnmse(ref: np.ndarray, pred: np.ndarray, eps: float = 1e-12) -> float:
    """Root normalized MSE: RMSE / RMS(ref)."""
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    mse = np.mean((pred - ref) ** 2)
    denom = np.mean(ref ** 2)
    return float(np.sqrt(mse / max(denom, eps)))


def ssim2d(ref: np.ndarray, pred: np.ndarray, data_range: float | None = None) -> float:
    """SSIM on float grids. Prefer skimage local SSIM; else global Wang formula.

    ``data_range`` should match the intensity span of the inputs (pass explicitly
    after ``_normalize_cut``, which clips to roughly ``[-5, 5]``).
    """
    ref = np.asarray(ref, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if data_range is None:
        data_range = float(
            max(ref.max(), pred.max()) - min(ref.min(), pred.min())
        )
        data_range = max(data_range, 1e-12)
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(ref, pred, data_range=data_range))
    except ImportError:
        x, y = ref.ravel(), pred.ravel()
        mu_x, mu_y = x.mean(), y.mean()
        sig_x, sig_y = x.std(), y.std()
        sig_xy = np.mean((x - mu_x) * (y - mu_y))
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
        den = (mu_x**2 + mu_y**2 + c1) * (sig_x**2 + sig_y**2 + c2)
        return float(num / den)


# ``_normalize_cut`` clips to ±clip (default 5) → intensity span used for SSIM.
_SSIM_DATA_RANGE_AFTER_NORMALIZE = 2.0 * 5.0


def transition_mask(img: np.ndarray, percentile: float = 90.0) -> np.ndarray:
    """Binary transition map from gradient magnitude (high = charge line)."""
    img = np.asarray(img, dtype=np.float64)
    gy, gx = np.gradient(img)
    mag = np.hypot(gx, gy)
    thr = float(np.percentile(mag, percentile))
    if thr <= 0:
        return np.zeros_like(mag, dtype=bool)
    return mag >= thr


def geometric_metrics(
    ref: np.ndarray,
    pred: np.ndarray,
    *,
    edge_percentile: float = 90.0,
) -> dict:
    """IoU / F1 / Hausdorff on transition-edge masks extracted from both grids.

    Edges are pixels whose gradient magnitude is above ``edge_percentile``.
    Hausdorff is the symmetric distance (max of both directed distances) in
    pixels; ``inf`` if either mask is empty. ``HD95`` replaces the max by the
    95th percentile and ``ASSD`` is the mean edge-to-nearest-edge distance in
    both directions; both are less dominated by a single stray edge.
    """
    ref_m = transition_mask(ref, percentile=edge_percentile)
    pred_m = transition_mask(pred, percentile=edge_percentile)

    inter = int(np.logical_and(ref_m, pred_m).sum())
    union = int(np.logical_or(ref_m, pred_m).sum())
    n_ref = int(ref_m.sum())
    n_pred = int(pred_m.sum())

    iou = inter / union if union > 0 else 1.0
    precision = inter / n_pred if n_pred > 0 else (1.0 if n_ref == 0 else 0.0)
    recall = inter / n_ref if n_ref > 0 else (1.0 if n_pred == 0 else 0.0)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    if n_ref == 0 or n_pred == 0:
        hd = 0.0 if (n_ref == 0 and n_pred == 0) else float("inf")
        hd95 = assd = hd
    else:
        pts_ref = np.column_stack(np.nonzero(ref_m))
        pts_pred = np.column_stack(np.nonzero(pred_m))
        hd = float(
            max(
                directed_hausdorff(pts_ref, pts_pred)[0],
                directed_hausdorff(pts_pred, pts_ref)[0],
            )
        )
        d_rp = cKDTree(pts_pred).query(pts_ref)[0]
        d_pr = cKDTree(pts_ref).query(pts_pred)[0]
        hd95 = float(max(np.percentile(d_rp, 95), np.percentile(d_pr, 95)))
        assd = float((d_rp.sum() + d_pr.sum()) / (d_rp.size + d_pr.size))

    return {
        "IoU": float(iou),
        "F1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "Hausdorff": hd,
        "HD95": hd95,
        "ASSD": assd,
        "n_ref_edge": n_ref,
        "n_pred_edge": n_pred,
        "ref_mask": ref_m,
        "pred_mask": pred_m,
    }


def compute_cut_metrics(
    ref: np.ndarray,
    pred: np.ndarray,
    *,
    cut: int,
    edge_percentile: float = 90.0,
) -> dict:
    """Pixel + geometry metrics for one cut.

    Raw ``signal_raw`` is DC-dominated (~1e-8 AC energy fraction), so both grids
    are passed through ``_normalize_cut`` (same as training) before scoring.
    """
    ref_n = u._normalize_cut(ref)
    pred_n = u._normalize_cut(pred)
    geo = geometric_metrics(ref_n, pred_n, edge_percentile=edge_percentile)
    return {
        "cut": int(cut),
        "rNMSE": rnmse(ref_n, pred_n),
        "SSIM": ssim2d(
            ref_n, pred_n, data_range=_SSIM_DATA_RANGE_AFTER_NORMALIZE
        ),
        "IoU": geo["IoU"],
        "F1": geo["F1"],
        "Hausdorff": geo["Hausdorff"],
        "HD95": geo["HD95"],
        "ASSD": geo["ASSD"],
        "precision": geo["precision"],
        "recall": geo["recall"],
    }


# ---------------------------------------------------------------------------
# Full-input vs mask-trained model on a test set
# ---------------------------------------------------------------------------

_TASKS = ("E_c", "alpha", "tc_meV")
_CUT_KEYS = ("SSIM", "Hausdorff", "HD95", "ASSD")


def _task_elements(task: str, n: int) -> list[tuple[int, int]]:
    """Predicted entries: alpha all n², E_c upper incl. diagonal, tc strict upper."""
    if task == "alpha":
        return [(i, j) for i in range(n) for j in range(n)]
    k = 1 if task == "tc_meV" else 0
    return [(i, j) for i in range(n) for j in range(i + k, n)]


def per_sample_r2(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-sample R² against the summed test-set variance of all elements.

    ``gt``, ``pred``: (N, k). The mean over samples equals the pooled
    (variance-weighted) R², dominated by the largest-variance elements.
    """
    denom = float(np.sum(gt.var(axis=0)))
    if denom <= 0:
        return np.full(gt.shape[0], np.nan)
    return 1.0 - np.sum((gt - pred) ** 2, axis=1) / denom


def per_sample_r2_uniform(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-sample R² with every element normalised by its own test-set variance.

    The mean over samples equals sklearn's ``r2_score`` (uniform average over
    elements), i.e. the value reported by ``eval.evaluate_checkpoint``.
    """
    var = gt.var(axis=0)
    keep = var > 0
    if not keep.any():
        return np.full(gt.shape[0], np.nan)
    return 1.0 - np.mean((gt[:, keep] - pred[:, keep]) ** 2 / var[keep], axis=1)


def image_observables(E_c: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, n, n) matrices → what a CSD in gate space mostly constrains.

    Returns diamond spacings ``E_ii / alpha_ii`` (N, n) and lever-arm slope
    ratios ``alpha_ij / alpha_ii`` for i != j (N, n(n-1)). Scaling E_c and
    alpha together leaves both unchanged.
    """
    a_diag = np.diagonal(alpha, axis1=1, axis2=2)
    spacing = np.diagonal(E_c, axis1=1, axis2=2) / a_diag
    off = ~np.eye(alpha.shape[1], dtype=bool)
    return spacing, (alpha / a_diag[:, :, None])[:, off]


def check_train_overlap(npz_paths, train_dataset: str, n_dots: int) -> int:
    """Count test datapoints whose working-dot ``E_c`` block occurs in the training data.

    ``train_dataset``: training ``cached.h5`` or a folder of ``datapoint_*/data.npz``
    (a folder containing ``cached.h5`` uses the cache).
    """
    def key(E):
        return np.round(np.asarray(E, float)[:n_dots, :n_dots], 10).tobytes()

    def npz_key(path):
        with np.load(path) as d:
            return key(d["E_c"][0])

    if os.path.isdir(train_dataset) and os.path.exists(u.get_dataset_cache_path(train_dataset)):
        train_dataset = u.get_dataset_cache_path(train_dataset)
    if train_dataset.endswith(".h5"):
        import h5py
        with h5py.File(train_dataset, "r") as f:
            seen = {key(f[k]["E_c"][0]) for k in f.keys()}
    else:
        seen = {npz_key(p) for p in u.list_datapoint_npz_paths(train_dataset)}
    return sum(npz_key(p) in seen for p in npz_paths)


def _resim_score(args):
    """Worker: splice → capacitances → QDarts → per-cut metrics. Never raises.

    Unphysical predictions (non-positive capacitances, large negative tc) and
    QDarts failures return NaN metrics plus the error message, so one bad
    datapoint does not abort the run.
    """
    pred, npz_path, gen_config, n_dots, edge_percentile, keep_resim = args
    data = load_datapoint(npz_path)
    original = u._signal_cuts(data[u.SIGNAL_NPZ_KEY])
    try:
        full = splice_predictions(pred, data, n_dots)
        C_DD, C_DG = matrices_to_capacitances(full["E_c"], full["alpha"])
        resim = np.stack(simulate_csds(C_DD, C_DG, full["tc_meV"], gen_config, data))
        cut_m = [
            compute_cut_metrics(original[c], resim[c], cut=c, edge_percentile=edge_percentile)
            for c in range(original.shape[0])
        ]
    except Exception as e:
        out = {k: [np.nan] * original.shape[0] for k in _CUT_KEYS}
        out.update(error=f"{type(e).__name__}: {e}", resim=None)
        return out
    out = {k: [m[k] for m in cut_m] for k in _CUT_KEYS}
    out.update(error=None, resim=resim if keep_resim else None)
    return out


def _predict_resim_metrics(
    run_dir, npz_paths, gen_config, *, device, edge_percentile, panel_idx, num_workers,
):
    """Predict every datapoint, then re-simulate and score (optionally in parallel)."""
    meta = load_run_metadata(run_dir)
    n_dots = int(meta["n_dots"])
    name = os.path.basename(os.path.normpath(run_dir))
    packed = None
    preds = []
    for npz in npz_paths:
        pred, packed = predict_datapoint(run_dir, npz, device=device, meta=meta, packed=packed)
        preds.append({t: np.asarray(pred[t], float)[:n_dots, :n_dots] for t in _TASKS})

    jobs = [
        (p, npz, gen_config, n_dots, edge_percentile, i == panel_idx)
        for i, (p, npz) in enumerate(zip(preds, npz_paths))
    ]
    scores = []
    pool = ProcessPoolExecutor(max_workers=num_workers) if num_workers > 1 else nullcontext()
    with pool as ex:
        for i, s in enumerate(ex.map(_resim_score, jobs) if ex else map(_resim_score, jobs)):
            if s["error"]:
                print(f"  [{name}] datapoint {i} failed: {s['error']}")
            scores.append(s)
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print(f"  [{name}] {i + 1}/{len(jobs)}")

    out = {f"pred_{t}": np.stack([p[t] for p in preds]) for t in _TASKS}
    for k in _CUT_KEYS:
        out[k] = np.asarray([s[k] for s in scores], float)
    out["failed"] = np.array([s["error"] is not None for s in scores])
    out["panel_resim"] = scores[panel_idx]["resim"]
    return out, meta, n_dots, jobs


def compare_full_vs_masked(
    run_full,
    run_masked,
    dataset_path,
    gen_config_path,
    *,
    n_samples: int | None = None,
    device=None,
    num_workers: int = 1,
    panel_idx: int = 0,
    edge_percentile: float = 90.0,
    train_dataset: str | None = None,
    save_path: str | None = None,
    verbose: bool = True,
) -> dict:
    """Score a full-input and a mask-trained run on the same test datapoints.

    For every datapoint, both models predict ``E_c`` / ``alpha`` / ``tc_meV``;
    the working-dot block is spliced into the ground truth (sensor rows kept),
    QDarts re-simulates every cut, and the re-simulation is compared with the
    stored full (unmasked) ``signal_raw``.

    Parameters
    ----------
    run_full, run_masked :
        Run directories. The masked run's ``train.img_cut_mask`` is applied to
        its inputs automatically.
    dataset_path :
        Folder of ``datapoint_*/data.npz`` (must not overlap the training set).
    gen_config_path :
        QDarts generation config used for the dataset.
    n_samples :
        Use the first N datapoints (``None`` = all).
    num_workers :
        Processes for the QDarts re-simulation (prediction stays in this process).
    panel_idx :
        Datapoint whose ground truth / masked view / masked re-sim is returned
        for the example panel (falls back to the first successful datapoint).
    train_dataset :
        Training ``cached.h5`` or datapoint folder for the leak check. ``None``
        tries the runs' own ``paths.dataset_path``; skipped if not found.
    save_path :
        If given, write the result as ``.npz``.

    Returns
    -------
    dict
        ``gt_<task>``, ``full_<task>``, ``masked_<task>``: (N, n, n) matrices;
        ``r2_{full,masked}_<task>``: per-sample pooled R² (N,);
        ``r2u_{full,masked}_<task>``: per-sample uniform (per-element) R² (N,);
        ``r2u_{full,masked}_{spacing,slope}``: uniform R² of ``image_observables``;
        ``{ssim,hausdorff,hd95,assd}_{full,masked}``: (N, n_cuts), NaN if failed;
        ``failed_{full,masked}``: (N,) bool;
        ``n_train_overlap``: leak-check count (-1 = skipped);
        ``panel_gt``, ``panel_masked``, ``panel_resim_raw``, ``panel_device``,
        ``mask_cfg`` (JSON), ``run_full``, ``run_masked``, ``data``, ``n_samples``.
    """
    npz_paths = u.list_datapoint_npz_paths(dataset_path)
    if n_samples:
        npz_paths = npz_paths[:n_samples]
    if not 0 <= panel_idx < len(npz_paths):
        raise IndexError(f"panel_idx {panel_idx} out of range (n={len(npz_paths)})")
    gen_config = json.load(open(gen_config_path))

    blocks = {}
    for tag, run in (("full", run_full), ("masked", run_masked)):
        print(f"{tag} model on {len(npz_paths)} samples …")
        blocks[tag] = _predict_resim_metrics(
            run, npz_paths, gen_config, device=device, edge_percentile=edge_percentile,
            panel_idx=panel_idx, num_workers=num_workers,
        )

    n_dots = blocks["full"][2]
    out = {"n_train_overlap": -1}
    candidates = [train_dataset] if train_dataset else sorted({
        blk[1]["confs"].get("paths", {}).get("dataset_path") for blk in blocks.values()
    } - {None})
    found = [p for p in candidates if os.path.exists(p)]
    if found:
        out["n_train_overlap"] = sum(check_train_overlap(npz_paths, p, n_dots) for p in found)
        if out["n_train_overlap"]:
            print(f"WARNING: {out['n_train_overlap']}/{len(npz_paths)} test datapoints "
                  f"also occur in the training data ({', '.join(found)})")
        elif verbose:
            print(f"leak check: no overlap with {', '.join(found)}")
    else:
        print(f"leak check skipped (training data not found: {candidates}); "
              "pass train_dataset=... to enable")

    for t in _TASKS:
        out[f"gt_{t}"] = np.stack([
            np.asarray(load_datapoint(p)[t][0], float)[:n_dots, :n_dots] for p in npz_paths
        ])
    gt_obs = image_observables(out["gt_E_c"], out["gt_alpha"])
    for tag, (res, _, _, _) in blocks.items():
        for t in _TASKS:
            out[f"{tag}_{t}"] = res[f"pred_{t}"]
            idx = _task_elements(t, n_dots)
            ys = np.column_stack([out[f"gt_{t}"][:, i, j] for i, j in idx])
            ps = np.column_stack([res[f"pred_{t}"][:, i, j] for i, j in idx])
            out[f"r2_{tag}_{t}"] = per_sample_r2(ys, ps)
            out[f"r2u_{tag}_{t}"] = per_sample_r2_uniform(ys, ps)
        obs = image_observables(res["pred_E_c"], res["pred_alpha"])
        for name, g, p in zip(("spacing", "slope"), gt_obs, obs):
            out[f"r2u_{tag}_{name}"] = per_sample_r2_uniform(g, p)
        for k in _CUT_KEYS:
            out[f"{k.lower()}_{tag}"] = res[k]
        out[f"failed_{tag}"] = res["failed"]

    # Example panel: what the masked model saw vs its re-simulation.
    res_m, meta_m, _, jobs_m = blocks["masked"]
    panel_resim = res_m["panel_resim"]
    if panel_resim is None:
        ok = np.flatnonzero(~res_m["failed"])
        if not ok.size:
            raise RuntimeError("masked re-simulation failed for every datapoint")
        print(f"panel datapoint {panel_idx} failed for the masked run; using {ok[0]}")
        panel_idx = int(ok[0])
        panel_resim = _resim_score(jobs_m[panel_idx][:-1] + (True,))["resim"]
    train_cfg = meta_m["confs"].get("train")
    img_size = u.resolve_img_size_cfg(train_cfg)
    mask_cfg = u.resolve_img_cut_mask_cfg(train_cfg)
    signal = load_datapoint(npz_paths[panel_idx])[u.SIGNAL_NPZ_KEY]
    imgs = u.prepare_model_images(signal, img_size=img_size)
    out.update(
        panel_gt=imgs.numpy()[:, 0],
        panel_masked=u.apply_img_cut_mask(imgs, mask_cfg).numpy()[:, 0],
        panel_resim_raw=panel_resim,
        panel_device=npz_paths[panel_idx],
        mask_cfg=json.dumps(mask_cfg),
        run_full=run_full,
        run_masked=run_masked,
        data=dataset_path,
        n_samples=len(npz_paths),
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        np.savez(save_path, **out)
        print("wrote", save_path)

    if verbose:
        _print_summary(out)
    return out


def _print_summary(out: dict) -> None:
    """Test-set R² (sklearn, as ``evaluate_checkpoint``) and mean image metrics."""
    n_dots = out["gt_E_c"].shape[1]

    def stacked(tag, t):
        if t in ("spacing", "slope"):
            obs = image_observables(out[f"{tag}_E_c"], out[f"{tag}_alpha"])
            return obs[0] if t == "spacing" else obs[1]
        return np.column_stack([out[f"{tag}_{t}"][:, i, j] for i, j in _task_elements(t, n_dots)])

    print(f"\n{'metric':28s} {'full':>8s} {'masked':>8s}")
    for t in (*_TASKS, "spacing", "slope"):
        ys = stacked("gt", t)
        kinds = (("uniform", "uniform_average"),) if t in ("spacing", "slope") else (
            ("uniform", "uniform_average"), ("pooled", "variance_weighted"))
        for label, multi in kinds:
            r = [r2_score(ys, stacked(tag, t), multioutput=multi) for tag in ("full", "masked")]
            print(f"  R2 {label:7s} {t:16s} {r[0]:8.3f} {r[1]:8.3f}")
    for k in _CUT_KEYS:
        k = k.lower()
        m = [np.nanmean(np.where(np.isfinite(out[f"{k}_{tag}"]), out[f"{k}_{tag}"], np.nan))
             for tag in ("full", "masked")]
        print(f"  {k:26s} {m[0]:8.3f} {m[1]:8.3f}")
    print(f"  {'failed re-sims':26s} {int(out['failed_full'].sum()):8d} "
          f"{int(out['failed_masked'].sum()):8d}")
