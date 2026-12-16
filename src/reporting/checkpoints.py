"""Load paper checkpoints: run dirs by seed, stored test matrices, physical metrics."""
from __future__ import annotations

import glob
import json
import os
import re

import h5py
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.reporting.style import TASKS, elements
from src.utilities.utils import flat_to_matrix

_SEED_RE = re.compile(r"_seed(\d+)")


def runs_by_seed(pattern: str) -> dict[int, str]:
    """Glob run dirs → ``{seed: path}``. Raise if none match."""
    found = sorted(glob.glob(pattern))
    out = {}
    for path in found:
        m = _SEED_RE.search(os.path.basename(path.rstrip("/")))
        if m is None:
            raise ValueError(f"cannot parse seed from {path}")
        out[int(m.group(1))] = path
    if not out:
        raise FileNotFoundError(f"no runs for pattern {pattern}")
    return out


def _undo_flat(zy: np.ndarray, zp: np.ndarray, task: str, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    med = np.asarray(stats[task]["train"]["median"], float)
    iqr = np.asarray(stats[task]["train"]["iqr"], float)
    y, p = zy * iqr + med, zp * iqr + med
    if task == "tc_meV":
        y, p = np.expm1(y), np.expm1(p)
    return y, p


def _task_stats(run_dir: str) -> dict:
    return json.load(open(os.path.join(run_dir, "results.json")))["train_params"]["stats_dict"]["outputs"]


def load_matrices(
    run_dir: str,
    n_dots: int = 3,
    tasks: tuple[str, ...] | list[str] = TASKS,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Stored test split → ``{task: (gt, pred)}`` as ``(N, n, n)`` physical matrices."""
    stats = _task_stats(run_dir)
    out = {}
    with h5py.File(os.path.join(run_dir, "results_and_history.h5"), "r") as f:
        pred = f["predictions"]
        for t in tasks:
            zy = np.asarray(pred[f"targets_{t}"], float)
            zp = np.asarray(pred[f"outputs_{t}"], float)
            y, p = _undo_flat(zy, zp, t, stats)
            out[t] = (
                np.stack([flat_to_matrix(v, t, n_dots) for v in y]),
                np.stack([flat_to_matrix(v, t, n_dots) for v in p]),
            )
    return out


def group_r2(run_dir: str, groups: tuple | list, n: int | None = None) -> list[float]:
    """Pooled R² per group from stored test matrices."""
    mats = load_matrices(run_dir)
    out = []
    for task, pairs in groups:
        gt, pr = mats[task]
        if n is not None:
            gt, pr = gt[:n], pr[:n]
        els = list(pairs) if pairs is not None else elements(task)
        y = np.column_stack([gt[:, i, j] for i, j in els])
        p = np.column_stack([pr[:, i, j] for i, j in els])
        ss = np.sum((y - y.mean(0)) ** 2)
        out.append(float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan"))
    return out


def physical_metrics(run_dir: str) -> dict[str, dict[str, float]]:
    """Test-split MSE / MAE / R² in physical units (flat vectors)."""
    stats = _task_stats(run_dir)
    out = {}
    with h5py.File(os.path.join(run_dir, "results_and_history.h5"), "r") as f:
        pred = f["predictions"]
        for t in TASKS:
            zy = np.asarray(pred[f"targets_{t}"], float)
            zp = np.asarray(pred[f"outputs_{t}"], float)
            y, p = _undo_flat(zy, zp, t, stats)
            out[t] = {
                "MSE": float(mean_squared_error(y, p)),
                "MAE": float(mean_absolute_error(y, p)),
                "R2": float(r2_score(y, p)),
            }
    return out
