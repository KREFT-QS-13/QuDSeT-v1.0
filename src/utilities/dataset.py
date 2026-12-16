"""Lazy PyTorch datasets for QDST training (signal_raw loaded per batch, not all in RAM)."""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Union

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import src.utilities.utils as u

QDSTOutputs = Union[torch.Tensor, Dict[str, torch.Tensor]]


def peek_image_shape(
    cache_path: Optional[str] = None,
    npz_path: Optional[str] = None,
    img_size: Optional[tuple[int, int]] = None,
    **_,
) -> tuple:
    """Return ``(B, 1, H, W)`` model input shape from ``signal_raw``.

    For mixed-resolution caches (format 4), native ``H, W`` come from datapoint 0;
    set ``img_size`` so the returned spatial size matches training preprocess.
    """
    if cache_path and os.path.isfile(cache_path):
        with h5py.File(cache_path, "r") as f:
            if not u.cache_has_trainable_signal(f):
                raise ValueError(
                    f"Cache missing trainable {u.SIGNAL_NPZ_KEY!r}; "
                    "re-run prepack for the signal_raw pipeline."
                )
            if u.cache_format_version(f) >= 4:
                B, H, W = f["datapoint_0"][u.SIGNAL_NPZ_KEY].shape
            else:
                _, B, H, W = f[u.SIGNAL_NPZ_KEY].shape
            out = [B, 1, H, W]
    elif npz_path:
        sample = u.load_folder_cut_images(npz_path, img_size=img_size)
        return tuple(sample.shape)
    else:
        raise ValueError("Provide cache_path or npz_path")
    if img_size is not None:
        out[-2], out[-1] = int(img_size[0]), int(img_size[1])
    return tuple(out)


def targets_at_index(outputs: QDSTOutputs, idx: int):
    if isinstance(outputs, dict):
        return {name: tensor[idx] for name, tensor in outputs.items()}
    return outputs[idx]


def unpack_qdst_batch(batch):
    """Unpack ``(imgs, context, targets[, node_coords])`` from a DataLoader batch."""
    imgs, context, targets = batch[0], batch[1], batch[2]
    node_coords = batch[3] if len(batch) == 4 else None
    return imgs, context, targets, node_coords


def collate_qdst_batch(batch):
    shapes = {tuple(sample[0].shape) for sample in batch}
    if len(shapes) > 1:
        raise ValueError(
            f"Mixed image shapes in batch: {sorted(shapes)}. "
            "Set train.img_size so every sample is resized before collate."
        )
    imgs = torch.stack([sample[0] for sample in batch])
    context = torch.stack([sample[1] for sample in batch])
    targets = batch[0][2]
    if isinstance(targets, dict):
        targets = {name: torch.stack([sample[2][name] for sample in batch]) for name in targets}
    else:
        targets = torch.stack([sample[2] for sample in batch])
    if len(batch[0]) == 4:
        node_coords = torch.stack([sample[3] for sample in batch])
        return imgs, context, targets, node_coords
    return imgs, context, targets


def _validate_outputs_length(outputs: QDSTOutputs, expected_len: int) -> None:
    if isinstance(outputs, dict):
        for name, tensor in outputs.items():
            if len(tensor) != expected_len:
                raise ValueError(
                    f"outputs[{name!r}] length {len(tensor)} != expected {expected_len}"
                )
        return
    if len(outputs) != expected_len:
        raise ValueError(f"outputs length {len(outputs)} != expected {expected_len}")


def _validate_node_coords(
    node_coords: Optional[torch.Tensor], expected_len: int
) -> Optional[torch.Tensor]:
    if node_coords is None:
        return None
    if not isinstance(node_coords, torch.Tensor):
        raise TypeError(f"node_coords must be a torch.Tensor, got {type(node_coords)}")
    if node_coords.ndim != 3 or node_coords.shape[-1] != 2:
        raise ValueError(
            f"node_coords must have shape (N, n_dots, 2), got {tuple(node_coords.shape)}"
        )
    if len(node_coords) != expected_len:
        raise ValueError(
            f"node_coords length {len(node_coords)} != expected {expected_len}"
        )
    return node_coords


def _sample_with_optional_coords(imgs, context, targets, node_coords, idx: int):
    if node_coords is None:
        return imgs, context, targets
    return imgs, context, targets, node_coords[idx]


class InMemoryQDSTDataset(Dataset):
    """Eager in-memory dataset; supports single-task tensor or multitask dict targets."""

    def __init__(
        self,
        imgs: torch.Tensor,
        context: torch.Tensor,
        outputs: QDSTOutputs,
        img_cut_mask_cfg: Optional[dict] = None,
        img_size: Optional[tuple[int, int]] = None,
        node_coords: Optional[torch.Tensor] = None,
    ):
        imgs = u.apply_img_resize(imgs, img_size)
        if img_cut_mask_cfg is not None:
            imgs = u.apply_img_cut_mask(imgs, img_cut_mask_cfg)
        self.imgs = imgs
        self.context = context
        self.outputs = outputs
        _validate_outputs_length(outputs, len(context))
        self.node_coords = _validate_node_coords(node_coords, len(context))

    def __len__(self) -> int:
        return len(self.context)

    def __getitem__(self, idx: int):
        return _sample_with_optional_coords(
            self.imgs[idx],
            self.context[idx],
            targets_at_index(self.outputs, idx),
            self.node_coords,
            idx,
        )


def h5_worker_init_fn(_worker_id: int) -> None:
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None and hasattr(worker_info.dataset, "_open_h5"):
        worker_info.dataset._open_h5()


class _CutMaskMixin:
    """Shared stripe/points occlusion with a cached spatial mask."""

    img_cut_mask_cfg: Optional[dict]
    _cached_mask: Optional[torch.Tensor]

    def _apply_cut_mask(self, imgs: torch.Tensor) -> torch.Tensor:
        if self.img_cut_mask_cfg is None:
            return imgs
        if self._cached_mask is None or self._cached_mask.shape[-2:] != imgs.shape[-2:]:
            h, w = int(imgs.shape[-2]), int(imgs.shape[-1])
            mask, _ = u.build_img_cut_mask(self.img_cut_mask_cfg, res=[h, w])
            self._cached_mask = mask
        mask = self._cached_mask
        while mask.ndim < imgs.ndim:
            mask = mask.unsqueeze(0)
        return imgs * mask.to(dtype=imgs.dtype)


class LazyQDSTDataset(_CutMaskMixin, Dataset):
    """Load cuts on demand from ``cached.h5`` ``signal_raw`` (format 3 or 4)."""

    def __init__(
        self,
        cache_path: str,
        split_indices: Sequence[int],
        context: torch.Tensor,
        outputs: QDSTOutputs,
        num_cuts: Optional[int] = None,
        img_cut_mask_cfg: Optional[dict] = None,
        img_size: Optional[tuple[int, int]] = None,
        node_coords: Optional[torch.Tensor] = None,
    ):
        self.cache_path = cache_path
        self.split_indices = np.asarray(split_indices, dtype=np.int64)
        self.context = context
        self.outputs = outputs
        self.num_cuts = num_cuts
        self.img_cut_mask_cfg = img_cut_mask_cfg
        self.img_size = img_size
        self._h5: Optional[h5py.File] = None
        self._cached_mask: Optional[torch.Tensor] = None
        _validate_outputs_length(self.outputs, len(self.split_indices))
        self.node_coords = _validate_node_coords(node_coords, len(self.split_indices))

    def _open_h5(self) -> None:
        if self._h5 is None:
            self._h5 = h5py.File(self.cache_path, "r")
            if not u.cache_has_trainable_signal(self._h5):
                raise ValueError(
                    f"Cache missing trainable {u.SIGNAL_NPZ_KEY!r}; "
                    "re-run prepack for the signal_raw pipeline."
                )

    def __len__(self) -> int:
        return len(self.split_indices)

    def _read_images(self, sample_idx: int) -> torch.Tensor:
        self._open_h5()
        return u.prepare_model_images(
            u.read_cache_signal_raw(self._h5, sample_idx),
            num_cuts=self.num_cuts,
            img_size=self.img_size,
        )

    def __getitem__(self, idx: int):
        sample_idx = int(self.split_indices[idx])
        imgs = self._apply_cut_mask(self._read_images(sample_idx))
        return _sample_with_optional_coords(
            imgs,
            self.context[idx],
            targets_at_index(self.outputs, idx),
            self.node_coords,
            idx,
        )


class FolderQDSTDataset(_CutMaskMixin, Dataset):
    """Load cuts on demand from folders via ``signal_raw`` → ``prepare_model_images``."""

    def __init__(
        self,
        npz_paths: Sequence[str],
        split_indices: Sequence[int],
        context: torch.Tensor,
        outputs: QDSTOutputs,
        num_cuts: Optional[int] = None,
        img_cut_mask_cfg: Optional[dict] = None,
        img_size: Optional[tuple[int, int]] = None,
        node_coords: Optional[torch.Tensor] = None,
    ):
        self.npz_paths = list(npz_paths)
        self.split_indices = np.asarray(split_indices, dtype=np.int64)
        self.context = context
        self.outputs = outputs
        self.num_cuts = num_cuts
        self.img_cut_mask_cfg = img_cut_mask_cfg
        self.img_size = img_size
        self._cached_mask: Optional[torch.Tensor] = None
        _validate_outputs_length(self.outputs, len(self.split_indices))
        self.node_coords = _validate_node_coords(node_coords, len(self.split_indices))

    def __len__(self) -> int:
        return len(self.split_indices)

    def _read_images(self, sample_idx: int) -> torch.Tensor:
        path = self.npz_paths[sample_idx]
        with np.load(path) as data:
            if u.SIGNAL_NPZ_KEY not in data:
                raise KeyError(
                    f"{path} has no {u.SIGNAL_NPZ_KEY!r}; "
                    "model inputs require raw signal grids."
                )
            return u.prepare_model_images(
                data[u.SIGNAL_NPZ_KEY],
                num_cuts=self.num_cuts,
                img_size=self.img_size,
            )

    def __getitem__(self, idx: int):
        sample_idx = int(self.split_indices[idx])
        imgs = self._apply_cut_mask(self._read_images(sample_idx))
        return _sample_with_optional_coords(
            imgs,
            self.context[idx],
            targets_at_index(self.outputs, idx),
            self.node_coords,
            idx,
        )


class LazyCarvedQDSTDataset(LazyQDSTDataset):
    """Lazy 4IL→3-dot carve: map virtual indices to parent ``signal_raw`` cut subsets."""

    def __init__(
        self,
        cache_path: str,
        split_indices: Sequence[int],
        parent_ids: Sequence[int],
        cut_ids: np.ndarray,
        context: torch.Tensor,
        outputs: QDSTOutputs,
        num_cuts: Optional[int] = 3,
        img_cut_mask_cfg: Optional[dict] = None,
        img_size: Optional[tuple[int, int]] = None,
        node_coords: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            cache_path,
            split_indices,
            context,
            outputs,
            num_cuts=num_cuts,
            img_cut_mask_cfg=img_cut_mask_cfg,
            img_size=img_size,
            node_coords=node_coords,
        )
        self.parent_ids = np.asarray(parent_ids, dtype=np.int64)
        self.cut_ids = np.asarray(cut_ids, dtype=np.int64)

    def _read_images(self, sample_idx: int) -> torch.Tensor:
        """``sample_idx`` is a virtual index; load parent signal and select carved cuts."""
        parent = int(self.parent_ids[sample_idx])
        cuts = self.cut_ids[sample_idx]
        self._open_h5()
        return u.prepare_model_images(
            u.read_cache_signal_raw(self._h5, parent)[cuts],
            num_cuts=self.num_cuts,
            img_size=self.img_size,
        )


class FolderCarvedQDSTDataset(FolderQDSTDataset):
    """Folder 4IL→3-dot carve: map virtual indices to parent NPZ cut subsets."""

    def __init__(
        self,
        npz_paths: Sequence[str],
        split_indices: Sequence[int],
        parent_ids: Sequence[int],
        cut_ids: np.ndarray,
        context: torch.Tensor,
        outputs: QDSTOutputs,
        num_cuts: Optional[int] = 3,
        img_cut_mask_cfg: Optional[dict] = None,
        img_size: Optional[tuple[int, int]] = None,
        node_coords: Optional[torch.Tensor] = None,
    ):
        super().__init__(
            npz_paths,
            split_indices,
            context,
            outputs,
            num_cuts=num_cuts,
            img_cut_mask_cfg=img_cut_mask_cfg,
            img_size=img_size,
            node_coords=node_coords,
        )
        self.parent_ids = np.asarray(parent_ids, dtype=np.int64)
        self.cut_ids = np.asarray(cut_ids, dtype=np.int64)

    def _read_images(self, sample_idx: int) -> torch.Tensor:
        """``sample_idx`` is a virtual index; load parent NPZ and select carved cuts."""
        parent = int(self.parent_ids[sample_idx])
        cuts = self.cut_ids[sample_idx]
        path = self.npz_paths[parent]
        with np.load(path) as data:
            if u.SIGNAL_NPZ_KEY not in data:
                raise KeyError(f"{path} has no {u.SIGNAL_NPZ_KEY!r}")
            signal = u._signal_cuts(data[u.SIGNAL_NPZ_KEY])
        return u.prepare_model_images(
            signal[cuts],
            num_cuts=self.num_cuts,
            img_size=self.img_size,
        )


def make_qdst_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    timeout: float = 120.0,
) -> DataLoader:
    use_workers = num_workers > 0
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_qdst_batch,
    }
    if use_workers:
        kwargs["timeout"] = float(timeout) if timeout and timeout > 0 else 0.0
    if isinstance(dataset, LazyQDSTDataset) and use_workers:
        kwargs["worker_init_fn"] = h5_worker_init_fn
        kwargs["persistent_workers"] = True
    elif isinstance(dataset, FolderQDSTDataset) and use_workers:
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)
