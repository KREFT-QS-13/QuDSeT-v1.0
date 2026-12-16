"""3-dot patches of larger devices: load, slice, transpose cuts, run a checkpoint.

Shared by the paper figures (Figs. 3, 4, 6, 7, 11).
"""
from __future__ import annotations

import numpy as np
import torch

import src.utilities.eval as ev
import src.utilities.model_utils as mu
import src.utilities.utils as u
from src.utilities.utils import flat_to_matrix

CTX_KEYS = ("v_offset", "x_voltage", "y_voltage", "cuts")
GT_KEYS = ("E_c", "alpha", "tc_meV")


def load_npz(path: str) -> dict:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def cut_index(cuts_axes: np.ndarray, gx: int, gy: int) -> int:
    """Index of the stored cut with gate ``gx`` on x and ``gy`` on y."""
    for c, ax in enumerate(np.asarray(cuts_axes)):
        if int(np.argmax(ax[0])) == gx and int(np.argmax(ax[1])) == gy:
            return c
    raise KeyError(f"no cut with x=gate {gx}, y=gate {gy} in this datapoint")


def add_transposed(data: dict) -> dict:
    """Append reverse-orientation cuts when missing (image transpose + 180°)."""
    axes = np.asarray(data["cuts"][0])
    have = {(int(np.argmax(a[0])), int(np.argmax(a[1]))) for a in axes}
    new = [c for c, a in enumerate(axes) if (int(np.argmax(a[1])), int(np.argmax(a[0]))) not in have]
    if not new:
        return data
    out = dict(data)
    out["signal_raw"] = np.concatenate(
        [data["signal_raw"], np.swapaxes(data["signal_raw"][:, new], -1, -2)[..., ::-1, ::-1]], axis=1)
    out["x_voltage"] = np.concatenate([data["x_voltage"], data["y_voltage"][:, new]], axis=1)
    out["y_voltage"] = np.concatenate([data["y_voltage"], data["x_voltage"][:, new]], axis=1)
    out["cuts"] = np.concatenate([data["cuts"], data["cuts"][:, new][:, :, ::-1]], axis=1)
    return out


def select_subsystem(data: dict, gates, sensor_gate: int) -> tuple[dict, dict]:
    """Return ``(sub, gt)`` for slot-ordered gates ``(g0, g1, g2)``."""
    g = [int(x) for x in gates]
    cols = g + [int(sensor_gate)]
    axes = data["cuts"][0]
    idx = [cut_index(axes, g[a], g[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
    sub = {
        "signal_raw": data["signal_raw"][:, idx],
        "v_offset": data["v_offset"][:, cols],
        "x_voltage": data["x_voltage"][:, idx],
        "y_voltage": data["y_voltage"][:, idx],
        "cuts": data["cuts"][:, idx][..., cols],
    }
    gt = {k: data[k][0][np.ix_(g, g)] for k in GT_KEYS}
    return sub, gt


def enumerate_ls(positions) -> dict:
    """All L-trominoes of unit-spaced dots: ``{name: (corner, v_arm, h_arm)}``."""
    pos = [tuple(np.round(np.asarray(p, float), 6)) for p in positions]
    idx = {p: i for i, p in enumerate(pos)}
    out = {}
    for c, (x, y) in enumerate(pos):
        for dy in (1, -1):
            for dx in (1, -1):
                v, h = idx.get((x, y + dy)), idx.get((x + dx, y))
                if v is not None and h is not None:
                    out[f"L{len(out) + 1}_c{c}v{v}h{h}"] = (c, v, h)
    return out


def required_cut_pairs(subsystems: dict) -> list:
    """Oriented (x_gate, y_gate) cuts needed by the sub-systems, first-use order."""
    cuts = []
    for g in subsystems.values():
        for a, b in ((0, 1), (0, 2), (1, 2)):
            pair = [int(g[a]), int(g[b])]
            if pair not in cuts:
                cuts.append(pair)
    return cuts


def h5_device_names(root, n: int | None = None) -> list[str]:
    """Sorted device group names under an h5 file or group."""
    names = sorted(
        [k for k in root.keys() if k.startswith("datapoint_")],
        key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or 0),
    )
    return names if n is None else names[:n]


def read_h5_device(group) -> dict:
    """h5py Group → dict of numpy arrays (npz-compatible, keep batch dim)."""
    return {k: np.asarray(group[k]) for k in group.keys()}


class SubsystemPredictor:
    """Run a trained QuDSeT checkpoint on 3-dot sub-system inputs."""

    def __init__(self, run_dir: str, device: str = "cpu"):
        self.device = torch.device(device)
        self.meta = ev.load_run_metadata(run_dir)
        train_cfg = self.meta["confs"].get("train")
        self.img_size = u.resolve_img_size_cfg(train_cfg)
        self.mask_cfg = u.resolve_img_cut_mask_cfg(train_cfg)
        self.tasks, self.n_dots = self.meta["task_names"], self.meta["n_dots"]
        self.no_offset = u.resolve_no_offset_cfg(self.meta["confs"].get("model"))
        self.size_inv = u.resolve_size_inv_cfg(self.meta["confs"].get("model"))
        self._model = None

    def images(self, sub: dict) -> torch.Tensor:
        return u.apply_img_cut_mask(
            u.prepare_model_images(sub["signal_raw"], img_size=self.img_size),
            self.mask_cfg,
        )

    def predict(self, subs: list[dict], batch_size: int = 32) -> list[dict]:
        """One ``{task: (n_dots, n_dots)}`` dict per input, in physical units."""
        imgs = torch.stack([self.images(s) for s in subs])
        ctx = torch.cat([
            u.create_context(
                {k: s[k] for k in CTX_KEYS},
                no_offset=self.no_offset,
                size_inv=self.size_inv,
            )
            for s in subs
        ])
        if self._model is None:
            self._model = ev.load_model_from_run(
                self.meta["run_dir"],
                context_vector_size=int(ctx.shape[-1]),
                device=self.device,
                meta=self.meta,
            )["model"]
        flat = {t: [] for t in self.tasks}
        with torch.no_grad():
            for i in range(0, len(subs), batch_size):
                p = mu.run_model_forward(
                    self._model,
                    imgs[i:i + batch_size].to(self.device),
                    ctx[i:i + batch_size].to(self.device),
                    tasks=self.tasks,
                    n_dots=self.n_dots,
                )
                for t in self.tasks:
                    flat[t].append(p[t].cpu().numpy())
        out = [dict() for _ in subs]
        for t in self.tasks:
            p = np.concatenate(flat[t])
            if self.meta["use_scaling"]:
                p = u.robust_scaling_reverse(p, ev._task_target_stats(self.meta["stats_dict"], t))
            for k in range(len(subs)):
                m = flat_to_matrix(p[k], t, self.n_dots)
                out[k][t] = np.expm1(m) if t == "tc_meV" else m
        return out
