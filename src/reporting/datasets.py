"""Load held-out paper devices (folder of ``datapoint_*/data.npz`` or a ``cached.h5``)."""
from __future__ import annotations

import h5py
import numpy as np

import src.utilities.utils as u


def datapoints(folder: str, n: int | None = None) -> list[str]:
    """Sorted ``datapoint_*/data.npz`` paths; optional first ``n``."""
    paths = u.list_datapoint_npz_paths(folder)
    return paths if n is None else paths[:n]


def take_cuts(sub: dict, idx) -> dict:
    """Keep cut indices ``idx`` on a 3-cut subsystem dict (``v_offset`` unchanged)."""
    idx = list(idx)
    return {
        "signal_raw": sub["signal_raw"][:, idx],
        "x_voltage": sub["x_voltage"][:, idx],
        "y_voltage": sub["y_voltage"][:, idx],
        "cuts": sub["cuts"][:, idx],
        "v_offset": sub["v_offset"],
    }


def held_out_cache_ids(cache: str, n: int | None, n_train_pool: int) -> np.ndarray:
    """Device ids in ``cached.h5`` with ``id >= n_train_pool``, then first ``n``."""
    with h5py.File(cache, "r") as f:
        ids = sorted(
            int("".join(ch for ch in name if ch.isdigit()) or 0)
            for name in f.keys()
            if name.startswith("datapoint_")
        )
    ids = [i for i in ids if i >= int(n_train_pool)]
    if n is not None:
        ids = ids[:n]
    return np.asarray(ids, dtype=int)


def load_cache_device(group) -> dict:
    """h5py Group ``datapoint_i`` → dict of numpy arrays."""
    return {k: np.asarray(group[k]) for k in group.keys()}


def load_cache_devices(cache: str, ids) -> list[dict]:
    with h5py.File(cache, "r") as f:
        return [load_cache_device(f[f"datapoint_{int(i)}"]) for i in ids]
