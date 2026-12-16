"""Carve 4IL samples into 3L / 3I subsystems and stitch predictions."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch

import src.utilities.utils as u

# 70-4IL-N0 base geometry: L = corner (0,1,2), I = horizontal line (0,2,3)
SUBSYSTEMS = {"L": (0, 1, 2), "I": (0, 2, 3)}
SENSOR_4 = 4


def _sq(x: np.ndarray) -> np.ndarray:
    """Drop leading singleton batch dims (handles NPZ (1,...) and list-of-arrays loads)."""
    x = np.asarray(x)
    while x.ndim >= 1 and x.shape[0] == 1:
        x = x[0]
    return x


def _cut_pair(cut_2xG: np.ndarray) -> tuple[int, int]:
    g0 = int(np.argmax(cut_2xG[0]))
    g1 = int(np.argmax(cut_2xG[1]))
    return (min(g0, g1), max(g0, g1))


def cut_ids_for_dots(cuts: np.ndarray, dots: tuple[int, ...]) -> list[int]:
    """Indices of the 3 pairwise cuts among ``dots`` (sensor excluded)."""
    cuts = _sq(cuts)
    want = {tuple(sorted(p)) for p in combinations(dots, 2)}
    pairs = [_cut_pair(cuts[b]) for b in range(cuts.shape[0])]
    order = {tuple(sorted(p)): k for k, p in enumerate(combinations(dots, 2))}
    ids = [i for i, p in enumerate(pairs) if p in want]
    if len(ids) != 3:
        raise ValueError(f"Expected 3 cuts for dots={dots}, got {ids} (pairs={pairs})")
    ids.sort(key=lambda i: order[pairs[i]])
    return ids


def carve_one(data: dict, dots: tuple[int, ...], sensor_idx: int = SENSOR_4) -> dict:
    """Carve one 4IL datapoint into a remapped 3-dot + sensor sample (batch dim 1).

    Includes ``signal_raw`` only when present on ``data``.
    """
    dots = tuple(int(d) for d in dots)
    keep = list(dots) + [sensor_idx]

    cuts = _sq(data["cuts"])
    ids = cut_ids_for_dots(cuts, dots)
    x_v = _sq(data["x_voltage"])[ids]  # (3, 3) scan window — not per-gate
    y_v = _sq(data["y_voltage"])[ids]
    v_off = _sq(data["v_offset"])[keep]
    cuts_sub = cuts[ids][:, :, keep]

    def submat(key: str) -> np.ndarray:
        m = _sq(data[key])
        return m[np.ix_(list(dots), list(dots))]

    out = {
        "cuts": cuts_sub[None],
        "x_voltage": x_v[None],
        "y_voltage": y_v[None],
        "v_offset": v_off[None],
        "E_c": submat("E_c")[None],
        "alpha": submat("alpha")[None],
        "tc_meV": submat("tc_meV")[None],
    }
    if "geometry" in data:
        # Same site order as remapped targets: subsystem dots, then sensor.
        g = _sq(data["geometry"])
        out["geometry"] = g[keep][None]
    if u.SIGNAL_NPZ_KEY in data:
        out[u.SIGNAL_NPZ_KEY] = _sq(data[u.SIGNAL_NPZ_KEY])[ids][None]
    return out


def expand_4il(
    data: dict,
    task_names: list[str] | tuple[str, ...],
    no_offset: bool,
    size_inv: bool = False,
    subsystems: dict[str, tuple[int, ...]] = SUBSYSTEMS,
) -> tuple[
    torch.Tensor,
    dict[str, torch.Tensor],
    np.ndarray,
    np.ndarray,
    list[str],
    torch.Tensor | None,
]:
    """Expand N 4IL parents into 2N virtual 3-dot samples (context + targets).

    Returns
    -------
    context : (2N, 3, C)
    outputs : {task: (2N, D)}
    parent_ids : (2N,) parent index in ``data``
    cut_ids : (2N, 3) cut indices into each parent's signal_raw
    sub_names : length-2N subsystem labels
    node_coords : (2N, 3, 2) carved qubit positions, or None if geometry absent
    """
    if "cuts" not in data:
        raise KeyError("expand_4il requires 'cuts' in dataset metadata")

    N = len(data["cuts"])
    ctx_rows: list[torch.Tensor] = []
    out_rows: dict[str, list[torch.Tensor]] = {t: [] for t in task_names}
    parent_ids: list[int] = []
    cut_id_rows: list[list[int]] = []
    sub_names: list[str] = []
    coord_rows: list[torch.Tensor] = []

    meta_keys = [k for k in data if k != u.SIGNAL_NPZ_KEY]
    for p in range(N):
        # Index one parent; wrap leading batch dim 1 for carve_one / create_* helpers.
        one = {k: np.asarray(data[k][p])[None, ...] for k in meta_keys}
        for name, dots in subsystems.items():
            ids = cut_ids_for_dots(one["cuts"], dots)
            carved = carve_one(one, dots)
            ctx = u.create_context(
                {k: carved[k] for k in ("v_offset", "x_voltage", "y_voltage", "cuts")},
                no_offset=no_offset,
                size_inv=size_inv,
            )
            outs = u.create_outputs_multi(carved, task_names, n_dots=3)
            ctx_rows.append(ctx[0])
            for t in task_names:
                out_rows[t].append(outs[t][0])
            parent_ids.append(p)
            cut_id_rows.append(ids)
            sub_names.append(name)
            if "geometry" in carved:
                coord_rows.append(u.create_node_coords(carved, n_dots=3)[0])

    context = torch.stack(ctx_rows, dim=0)
    outputs = {t: torch.stack(out_rows[t], dim=0) for t in task_names}
    node_coords = (
        torch.stack(coord_rows, dim=0) if len(coord_rows) == len(ctx_rows) else None
    )
    return (
        context,
        outputs,
        np.asarray(parent_ids, dtype=np.int64),
        np.asarray(cut_id_rows, dtype=np.int64),
        sub_names,
        node_coords,
    )


def split_virtual_by_parent(
    parent_ids: np.ndarray,
    val_split: float,
    test_split: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train/val/test virtual indices; both subsystems of a parent stay together."""
    from sklearn.model_selection import train_test_split

    parents = np.unique(parent_ids)
    train_p, test_p = train_test_split(
        parents, test_size=test_split, random_state=random_state
    )
    train_p, val_p = train_test_split(
        train_p, test_size=val_split, random_state=random_state
    )

    def _virt(ps: np.ndarray) -> np.ndarray:
        mask = np.isin(parent_ids, ps)
        return np.where(mask)[0].astype(np.int64)

    return _virt(train_p), _virt(val_p), _virt(test_p)


def stitch_mean(
    blocks: dict[str, np.ndarray],
    index_maps: dict[str, tuple[int, ...]],
    n_full: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-fuse 3×3 blocks into ``n_full``×``n_full``. Unfilled → NaN (e.g. (1,3))."""
    acc = np.zeros((n_full, n_full), dtype=np.float64)
    cnt = np.zeros((n_full, n_full), dtype=np.int32)
    for name, block in blocks.items():
        idx = list(index_maps[name])
        b = np.asarray(block, dtype=np.float64)
        for a, i in enumerate(idx):
            for c, j in enumerate(idx):
                acc[i, j] += b[a, c]
                cnt[i, j] += 1
    out = np.full((n_full, n_full), np.nan, dtype=np.float64)
    m = cnt > 0
    out[m] = acc[m] / cnt[m]
    return out, cnt


def masked_metrics(pred: np.ndarray, truth: np.ndarray, count: np.ndarray) -> dict:
    """RMSE / MAE / R² on entries with count > 0."""
    m = np.asarray(count) > 0
    yt = np.asarray(truth, dtype=np.float64)[m]
    yp = np.asarray(pred, dtype=np.float64)[m]
    mse = float(np.mean((yt - yp) ** 2))
    mae = float(np.mean(np.abs(yt - yp)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot
    return {"rmse": mse ** 0.5, "mae": mae, "r2": r2, "n_elem": int(m.sum())}
