"""QDarts re-simulation helpers used by Figs. 5–7 (noise, masked round-trip, virtual gates)."""
from __future__ import annotations

import os

import numpy as np

import src.utilities.csd_reconstruction as cr
import src.utilities.utils as u
from src.reporting.style import TASKS, elements
from qdarts.experiment import Experiment


def per_device_r2(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """``y``, ``p``: (N, k) in scaled space → (N,) per-device R² vs test-set element variances."""
    return 1 - np.sum((y - p) ** 2, axis=1) / np.sum(y.var(0))


def noise_level(x) -> np.ndarray:
    """Robust noise of (N, 3, 1, H, W) cuts: MAD of second difference / sqrt(6)."""
    return np.array([
        np.median(np.abs(np.diff(xi[:, 0], 2, axis=-1)) / 0.6745 / np.sqrt(6))
        for xi in x
    ])


def element_stack(mats: np.ndarray, task: str) -> np.ndarray:
    """(N, 3, 3) → (N, k) column-stack of ``elements(task)``."""
    return np.column_stack([mats[:, i, j] for i, j in elements(task)])


def per_sample_r2(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(N, k) → (N,) R² vs test-set variance of each element."""
    denom = float(np.sum(gt.var(axis=0)))
    if denom <= 0:
        return np.full(gt.shape[0], np.nan)
    return 1.0 - np.sum((gt - pred) ** 2, axis=1) / denom


def predict_resim_metrics(
    run_dir: str,
    npz_paths: list[str],
    gen_cfg: dict,
    tasks: tuple[str, ...] | list[str] = TASKS,
    *,
    device: str = "cpu",
    edge_percentile: float = 90.0,
) -> dict:
    """Predict → splice → re-sim → cut metrics for every datapoint."""
    from src.utilities.eval import load_run_metadata

    meta = load_run_metadata(run_dir)
    n_dots = int(meta["n_dots"])
    packed = None
    preds = {t: [] for t in tasks}
    ssim, hausdorff = [], []
    for i, npz in enumerate(npz_paths):
        pred, packed = cr.predict_datapoint(
            run_dir, npz, device=device, meta=meta, packed=packed,
        )
        data = cr.load_datapoint(npz)
        full = cr.splice_predictions(pred, data, n_dots)
        C_DD, C_DG = cr.matrices_to_capacitances(full["E_c"], full["alpha"])
        resim = np.stack(cr.simulate_csds(C_DD, C_DG, full["tc_meV"], gen_cfg, data))
        original = u._signal_cuts(data[u.SIGNAL_NPZ_KEY])
        cut_m = [
            cr.compute_cut_metrics(
                original[c], resim[c], cut=c, edge_percentile=edge_percentile,
            )
            for c in range(original.shape[0])
        ]
        for t in tasks:
            preds[t].append(np.asarray(pred[t], float)[:n_dots, :n_dots])
        ssim.append([m["SSIM"] for m in cut_m])
        hausdorff.append([m["Hausdorff"] for m in cut_m])
        if (i + 1) % 10 == 0 or i + 1 == len(npz_paths):
            print(f"  [{os.path.basename(run_dir)}] {i + 1}/{len(npz_paths)}")
    out = {f"pred_{t}": np.stack(preds[t]) for t in tasks}
    out["ssim"] = np.asarray(ssim, float)
    out["hausdorff"] = np.asarray(hausdorff, float)
    out["_meta"] = meta
    out["_packed"] = packed
    return out


def panel_images(
    run_dir: str,
    npz_path: str,
    gen_cfg: dict,
    *,
    device: str = "cpu",
    meta,
    packed,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict | None]:
    """GT / model-view (masked if trained so) / re-sim cuts for one device."""
    pred, _ = cr.predict_datapoint(
        run_dir, npz_path, device=device, meta=meta, packed=packed,
    )
    data = cr.load_datapoint(npz_path)
    n_dots = int(meta["n_dots"])
    full = cr.splice_predictions(pred, data, n_dots)
    C_DD, C_DG = cr.matrices_to_capacitances(full["E_c"], full["alpha"])
    resim = np.stack(cr.simulate_csds(C_DD, C_DG, full["tc_meV"], gen_cfg, data))
    train_cfg = meta["confs"].get("train")
    img_size = u.resolve_img_size_cfg(train_cfg)
    mask_cfg = u.resolve_img_cut_mask_cfg(train_cfg)
    gt = u.prepare_model_images(data[u.SIGNAL_NPZ_KEY], img_size=img_size).numpy()[:, 0]
    view = u.apply_img_cut_mask(
        u.prepare_model_images(data[u.SIGNAL_NPZ_KEY], img_size=img_size), mask_cfg,
    ).numpy()[:, 0]
    return gt, view, resim, mask_cfg


def virtual_axes(alpha_q: np.ndarray) -> np.ndarray:
    """Column k = virtual axis of dot k: ``inv(alpha) * diag(alpha)``."""
    inv = np.linalg.inv(alpha_q)
    return inv * np.diag(alpha_q)[None, :]


def tilts(alpha_true_q, mx, my, x: int, y: int) -> tuple[float, float]:
    nx = np.array([alpha_true_q[x] @ mx, alpha_true_q[x] @ my])
    ny = np.array([alpha_true_q[y] @ mx, alpha_true_q[y] @ my])
    tx = np.degrees(np.arctan2(abs(nx[1]), abs(nx[0])))
    ty = np.degrees(np.arctan2(abs(ny[0]), abs(ny[1])))
    return float(tx), float(ty)


def scan(d: dict, gen_cfg: dict, axes_full: np.ndarray, cut_idx: int, compensate: bool) -> np.ndarray:
    """QDarts CSD of the true device along ``axes_full`` (2, Ng)."""
    qd = gen_cfg["qdarts"]
    s = gen_cfg["sensor_config"]["sensor_idx"]
    exp = Experiment(
        {"C_DD": np.abs(d["C_tilde_DD"][0]) * 1e18, "C_Dg": np.abs(d["C_DG"][0]) * 1e18, "ks": None},
        {
            "tunnel_couplings": d["tc_meV"][0] * 1e-3,
            "temperature": qd["temperature"],
            "energy_range_factor": qd["energy_range_factor"],
        },
        {
            "sensor_dot_indices": [s],
            "sensor_detunings": qd["sensor_detunings"],
            "noise_amplitude": qd["noise_amplitude"],
            "peak_width_multiplier": qd["peak_width_multiplier"],
        },
    )
    xv, yv = d["x_voltage"][0][cut_idx], d["y_voltage"][0][cut_idx]
    out = exp.generate_CSD(
        plane_axes=axes_full,
        x_voltages=np.linspace(xv[0], xv[1], int(xv[2])),
        y_voltages=np.linspace(yv[0], yv[1], int(yv[2])),
        v_offset=d["v_offset"][0],
        compute_polytopes=False,
        compensate_sensors=compensate,
        use_virtual_gates=False,
        use_sensor_signal=True,
    )
    return np.flipud(out[4][:, :, 0].T)
