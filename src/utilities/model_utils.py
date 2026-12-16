import sys
import h5py, os, csv, json
import math
import numpy as np
import copy
import pandas as pd
from datetime import datetime
import traceback

import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
import torchvision.transforms.functional as F
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tqdm import tqdm

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

import src.utilities.utils as u
from src.utilities.dataset import (
    FolderCarvedQDSTDataset,
    FolderQDSTDataset,
    InMemoryQDSTDataset,
    LazyCarvedQDSTDataset,
    LazyQDSTDataset,
    collate_qdst_batch,
    make_qdst_dataloader,
    unpack_qdst_batch,
)
sys.path.append('./qdarts')
from qdarts.experiment import Experiment
from qdarts.plotting import plot_polytopes

from src.models.QDST import QDST
from src.utilities.diagnostics import QDSTDiagnostics, diagnostics_enabled
from src.utilities.grad_norm import GradNormBalancer, grad_norm_config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _expand_context_if_needed(context_batch, imgs_batch):
    """Ensure context is (batch, B, context_vector_size)."""
    if context_batch.dim() == 2:
        num_measurements = imgs_batch.shape[1]
        context_batch = context_batch.unsqueeze(1).expand(-1, num_measurements, -1)
    return context_batch


def run_model_forward(
    model: QDST,
    imgs_batch,
    context_batch,
    tasks: list[str],
    n_dots=None,
    node_coords=None,
    return_attention=False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run QDST forward and return flat outputs matching create_outputs format.

    ``node_coords`` optional ``(M, n_dots, 2)`` qubit positions for geometry PE.
    When None, ``encode`` falls back to integer indices ``0..n_dots-1``.
    """
    context_batch = _expand_context_if_needed(context_batch, imgs_batch)
    n = n_dots if n_dots is not None else getattr(model, "n_dots", None)
    if n is None:
        raise ValueError("n_dots must be set on the model or passed to run_model_forward")

    hidden, z_flat, pe, N, attn_w = model.encode(
        imgs_batch, context_batch, node_coords=node_coords, n_dots=n,
    )
    preds = {}
    for name in tasks:
        out = model.decode(hidden, z_flat, pe, N, mask=None, task=name)
        task_cfg = getattr(model, "tasks_cfg", {}).get(name) if hasattr(model, "tasks_cfg") else None
        if u.is_vector_task(name, task_cfg) or name in getattr(model, "vector_heads", {}):
            preds[name] = out
        else:
            preds[name] = u.matrix_to_flat(out, name)

    if not return_attention:
        return preds

    branch_weights = attn_w.mean(dim=1).mean(dim=1) if attn_w is not None else None
    return preds, branch_weights


def _split_outputs(outputs, indices):
    if isinstance(outputs, dict):
        return {name: tensor[indices] for name, tensor in outputs.items()}
    return outputs[indices]


def _outputs_to_device(outputs, device):
    if isinstance(outputs, dict):
        return {name: tensor.to(device) for name, tensor in outputs.items()}
    return outputs.to(device)


def _targets_to_device(target, device):
    if isinstance(target, dict):
        return {name: tensor.to(device) for name, tensor in target.items()}
    return target.to(device)


# ----------------------------- TRAINING
def divide_dataset(
    context,
    outputs,
    batch_size,
    val_split,
    test_split,
    random_state,
    device=DEVICE,
    use_scaling=False,
    imgs=None,
    cache_path=None,
    npz_paths=None,
    dataloader_num_workers=4,
    dataloader_timeout=120.0,
    num_cuts=None,
    img_cut_mask_cfg=None,
    img_size=None,
    parent_ids=None,
    carve_cut_ids=None,
    node_coords=None,
):
    """
    Split dataset into train/val/test sets and create DataLoaders for QDST.

    Images are loaded lazily from cache or folders when ``cache_path`` / ``npz_paths``
    is provided (low RAM). Pass ``imgs`` (N, B, 1, H, W) only for eager in-memory loading.
    ``dataloader_timeout`` (seconds) aborts a stalled multi-worker fetch instead of hanging.
    When ``img_size`` is set, every image is bilinear-resized to that ``(H, W)`` before
    any cut-mask. When ``img_cut_mask_cfg`` is set, a stripes or points occlusion mask
    is applied to every image before it is returned by the dataset (train/val/test).

    When ``parent_ids`` and ``carve_cut_ids`` are set (``4IL_divide``), splits are
    parent-aware and images are carved lazily from the parent signal.

    ``node_coords`` optional ``(N, n_dots, 2)`` qubit positions for geometry PE.
    """
    if not isinstance(context, torch.Tensor):
        raise TypeError(f"context must be a torch.Tensor, got {type(context)}")
    if not isinstance(outputs, torch.Tensor) and not isinstance(outputs, dict):
        raise TypeError(f"outputs must be a torch.Tensor or dict, got {type(outputs)}")
    if isinstance(outputs, dict) and not outputs:
        raise ValueError("outputs dict must not be empty")
    if node_coords is not None:
        if not isinstance(node_coords, torch.Tensor):
            raise TypeError(f"node_coords must be a torch.Tensor, got {type(node_coords)}")
        if node_coords.shape[0] != context.shape[0]:
            raise ValueError(
                f"node_coords length {node_coords.shape[0]} != context length {context.shape[0]}"
            )

    use_carve = parent_ids is not None
    if use_carve and carve_cut_ids is None:
        raise ValueError("carve_cut_ids is required when parent_ids is set (4IL_divide)")
    if use_carve and imgs is not None:
        raise ValueError("4IL_divide does not support eager imgs; use cache_path or npz_paths")

    use_lazy = cache_path is not None or npz_paths is not None
    if not use_lazy:
        if imgs is None:
            raise ValueError("Provide imgs or a lazy source (cache_path / npz_paths)")
        if not isinstance(imgs, torch.Tensor):
            raise TypeError(f"imgs must be a torch.Tensor, got {type(imgs)}")

    num_samples = context.shape[0]
    if use_carve:
        from src.utilities.subsystems import split_virtual_by_parent
        parent_ids = np.asarray(parent_ids, dtype=np.int64)
        if len(parent_ids) != num_samples:
            raise ValueError(
                f"parent_ids length {len(parent_ids)} != context length {num_samples}"
            )
        train_indices, val_indices, test_indices = split_virtual_by_parent(
            parent_ids, val_split, test_split, random_state
        )
        print("4IL_divide: parent-aware train/val/test split (L+I stay together).")
    else:
        indices = np.arange(num_samples)
        train_indices, test_indices = train_test_split(
            indices, test_size=test_split, random_state=random_state
        )
        train_indices, val_indices = train_test_split(
            train_indices, test_size=val_split, random_state=random_state
        )

    print(f"\nTrain dataset length: {len(train_indices)} out of {num_samples}. ({len(train_indices)/num_samples*100:.2f}%).")
    print(f"Val dataset length: {len(val_indices)} out of {num_samples}. ({len(val_indices)/num_samples*100:.2f}%).")
    print(f"Test dataset length: {len(test_indices)} out of {num_samples}. ({len(test_indices)/num_samples*100:.2f}%).")
    if use_lazy:
        print(
            f"Using lazy image loading ({dataloader_num_workers} DataLoader workers, "
            f"timeout={dataloader_timeout}s).\n"
        )
    else:
        print()
    if img_size is not None:
        print(f"Image preprocessing img_size: {list(img_size)} (bilinear resize)")
    else:
        print("Image preprocessing img_size: OFF (native resolution)")
    if img_cut_mask_cfg is not None:
        print(
            f"Input augmentation img_cut_mask: ON "
            f"({u.format_img_cut_mask_cfg(img_cut_mask_cfg)})"
        )
    else:
        print("Input augmentation img_cut_mask: OFF (full images)")
    if node_coords is not None:
        print(f"Geometry PE node_coords: ON shape={tuple(node_coords.shape)}")
    else:
        print("Geometry PE node_coords: OFF (integer index PE)")

    stats_dict = None
    if use_scaling:
        print("Using robust scaling for outputs...")
      
        outputs_train, outputs_val, outputs_test = {}, {}, {}
        stats_dict = {'outputs': {}}
        for task_name, task_outputs in outputs.items():
            outputs_stats = u.robust_scaling_fit(task_outputs[train_indices].numpy())
            train_scaled, stats_train = u.robust_scaling(
                task_outputs[train_indices].numpy(), outputs_stats)
            val_scaled, stats_val = u.robust_scaling(
                task_outputs[val_indices].numpy(), outputs_stats)
            test_scaled, stats_test = u.robust_scaling(
                task_outputs[test_indices].numpy(), outputs_stats)
            outputs_train[task_name] = torch.tensor(train_scaled, dtype=torch.float32)
            outputs_val[task_name] = torch.tensor(val_scaled, dtype=torch.float32)
            outputs_test[task_name] = torch.tensor(test_scaled, dtype=torch.float32)
            stats_dict['outputs'][task_name] = {
                'train': stats_train,
                'val': stats_val,
                'test': stats_test,
            }
    else:
        outputs_train = _split_outputs(outputs, train_indices)
        outputs_val = _split_outputs(outputs, val_indices)
        outputs_test = _split_outputs(outputs, test_indices)

    context_train = context[train_indices]
    context_val = context[val_indices]
    context_test = context[test_indices]
    coords_train = node_coords[train_indices] if node_coords is not None else None
    coords_val = node_coords[val_indices] if node_coords is not None else None
    coords_test = node_coords[test_indices] if node_coords is not None else None

    if use_lazy:
        if use_carve:
            n_cuts = num_cuts if num_cuts is not None else 3
            def _carved(cls, source, indices, ctx, outs, coords):
                return cls(
                    source, indices, parent_ids, carve_cut_ids, ctx, outs,
                    num_cuts=n_cuts, img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
                    node_coords=coords,
                )
            if cache_path is not None:
                train_dataset = _carved(LazyCarvedQDSTDataset, cache_path, train_indices, context_train, outputs_train, coords_train)
                val_dataset = _carved(LazyCarvedQDSTDataset, cache_path, val_indices, context_val, outputs_val, coords_val)
                test_dataset = _carved(LazyCarvedQDSTDataset, cache_path, test_indices, context_test, outputs_test, coords_test)
            else:
                train_dataset = _carved(FolderCarvedQDSTDataset, npz_paths, train_indices, context_train, outputs_train, coords_train)
                val_dataset = _carved(FolderCarvedQDSTDataset, npz_paths, val_indices, context_val, outputs_val, coords_val)
                test_dataset = _carved(FolderCarvedQDSTDataset, npz_paths, test_indices, context_test, outputs_test, coords_test)
        elif cache_path is not None:
            train_dataset = LazyQDSTDataset(
                cache_path, train_indices, context_train, outputs_train,
                num_cuts=num_cuts,
                img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
                node_coords=coords_train,
            )
            val_dataset = LazyQDSTDataset(
                cache_path, val_indices, context_val, outputs_val,
                num_cuts=num_cuts,
                img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
                node_coords=coords_val,
            )
            test_dataset = LazyQDSTDataset(
                cache_path, test_indices, context_test, outputs_test,
                num_cuts=num_cuts,
                img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
                node_coords=coords_test,
            )
        else:
            train_dataset = FolderQDSTDataset(
                npz_paths, train_indices, context_train, outputs_train,
                num_cuts=num_cuts, img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
                node_coords=coords_train)
            val_dataset = FolderQDSTDataset(
                npz_paths, val_indices, context_val, outputs_val,
                num_cuts=num_cuts, img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
                node_coords=coords_val)
            test_dataset = FolderQDSTDataset(
                npz_paths, test_indices, context_test, outputs_test,
                num_cuts=num_cuts, img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
                node_coords=coords_test)

        train_loader = make_qdst_dataloader(
            train_dataset, batch_size, shuffle=True, num_workers=dataloader_num_workers,
            device=device, timeout=dataloader_timeout)
        val_loader = make_qdst_dataloader(
            val_dataset, batch_size, shuffle=False, num_workers=dataloader_num_workers,
            device=device, timeout=dataloader_timeout)
        test_loader = make_qdst_dataloader(
            test_dataset, batch_size, shuffle=False, num_workers=dataloader_num_workers,
            device=device, timeout=dataloader_timeout)
    else:
        imgs_train = imgs[train_indices].to(device)
        imgs_val = imgs[val_indices].to(device)
        imgs_test = imgs[test_indices].to(device)
        outputs_train = _outputs_to_device(outputs_train, device)
        outputs_val = _outputs_to_device(outputs_val, device)
        outputs_test = _outputs_to_device(outputs_test, device)
        context_train = context_train.to(device)
        context_val = context_val.to(device)
        context_test = context_test.to(device)
        if coords_train is not None:
            coords_train = coords_train.to(device)
            coords_val = coords_val.to(device)
            coords_test = coords_test.to(device)

        train_dataset = InMemoryQDSTDataset(
            imgs_train, context_train, outputs_train,
            img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
            node_coords=coords_train)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_qdst_batch)

        val_dataset = InMemoryQDSTDataset(
            imgs_val, context_val, outputs_val,
            img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
            node_coords=coords_val)
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_qdst_batch)

        test_dataset = InMemoryQDSTDataset(
            imgs_test, context_test, outputs_test,
            img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
            node_coords=coords_test)
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_qdst_batch)

    return train_loader, val_loader, test_loader, stats_dict

def compute_task_losses(
    criterion,
    outputs,
    targets,
    normalize_by_task_dim: bool = True,
) -> dict[str, torch.Tensor]:
    """Per-task scalar MSE losses (differentiable)."""
    losses = {}
    for name, pred in outputs.items():
        task_loss = criterion(pred, targets[name])
        if normalize_by_task_dim:
            task_loss = task_loss / targets[name].shape[1]
        losses[name] = task_loss
    return losses


def calculate_loss(criterion, outputs, targets, tasks_cfg: dict[str, dict], normalize_by_task_dim: bool = True):
    """
    Calculate loss with different coefficients for each task. 
    In order to balance the learning of the model.
    
    Args:
        criterion: Loss function (e.g., nn.MSELoss())
        outputs: Predicted values, shape (batch_size, output_dim)
        targets: True values, shape (batch_size, output_dim)
        tasks_cfg: Configuration for each task
        normalize_by_task: Normalize the loss by the task weight
    
    Returns:
        Combined loss with different weights for each task
    """
    losses = compute_task_losses(criterion, outputs, targets, normalize_by_task_dim)
    total_loss = sum(float(tasks_cfg[name]['weight']) * losses[name] for name in outputs.keys())
    return total_loss, {k: float(v.item()) for k, v in losses.items()}


_QDST_PARAM_PREFIXES = {
    'encoder': ('encoder.',),
    'transformer': (
        'context_encoder.', 'branch_fusion.', 'encoder_blocks.', 'pma.', 'pos_enc.',
    ),
}


def _qdst_param_group_name(param_name: str) -> str:
    if param_name.startswith('encoder.'):
        return 'encoder'
    if param_name.startswith('decoders.') or param_name.startswith('vector_heads.'):
        parts = param_name.split('.')
        return f'decoder.{parts[1]}' if len(parts) > 1 else 'decoder'
    for group, prefixes in _QDST_PARAM_PREFIXES.items():
        if param_name.startswith(prefixes):
            return group
    return 'transformer'


def _disc_lr_multiplier(disc: dict, group_name: str) -> float:
    key = f'{group_name}_lr_multiplier'
    if key in disc:
        return float(disc[key])
    if group_name.startswith('decoder.'):
        return float(disc.get('decoder_lr_multiplier', 2.0))
    defaults = {'encoder': 0.1, 'transformer': 1.0}
    return float(defaults.get(group_name, 1.0))


def build_qdst_optimizer(model: QDST, learning_rate: float, train_config: dict | None = None):
    """Build AdamW with optional per-module learning rates (encoder / transformer / decoder per task)."""
    train_config = train_config or {}
    opt_cfg = train_config.get('optimizer', {})
    weight_decay = float(opt_cfg.get('weight_decay', 1e-4))
    disc = opt_cfg.get('discriminative_lr', {})
    use_disc = bool(disc.get('enabled', False))

    if not use_disc:
        return optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    buckets: dict[str, list] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        group = _qdst_param_group_name(name)
        buckets.setdefault(group, []).append(param)

    param_groups = []
    for group_name, params in buckets.items():
        if not params:
            continue
        lr = learning_rate * _disc_lr_multiplier(disc, group_name)
        param_groups.append({
            'params': params,
            'lr': lr,
            'name': group_name,
            'weight_decay': weight_decay,
        })
    return optim.AdamW(param_groups)


def _resolve_scheduler_type(train_config: dict | None, use_lr_scheduler: bool) -> str:
    sched_cfg = (train_config or {}).get('lr_scheduler', {})
    if 'type' in sched_cfg:
        return sched_cfg['type']
    return 'plateau' if use_lr_scheduler else 'none'


def build_lr_scheduler(optimizer, epochs: int, train_config: dict | None, use_lr_scheduler: bool):
    """Return (scheduler, scheduler_type). scheduler may be None."""
    sched_type = _resolve_scheduler_type(train_config, use_lr_scheduler)
    sched_cfg = (train_config or {}).get('lr_scheduler', {})

    if sched_type == 'none':
        return None, 'none'
    if sched_type == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=float(sched_cfg.get('factor', 0.5)),
            patience=int(sched_cfg.get('patience', 5)),
            threshold_mode='rel',
            threshold=float(sched_cfg.get('threshold', 1e-3)),
            cooldown=int(sched_cfg.get('cooldown', 2)),
            min_lr=float(sched_cfg.get('min_lr', 1e-6)),
        ), 'plateau'
    if sched_type == 'cosine_warmup':
        warmup_epochs = int(sched_cfg.get('warmup_epochs', 5))
        min_lr_ratio = float(sched_cfg.get('min_lr_ratio', 0.01))

        def lr_lambda(epoch: int) -> float:
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            denom = max(epochs - warmup_epochs, 1)
            progress = min(max((epoch - warmup_epochs) / denom, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda), 'cosine_warmup'

    raise ValueError(
        f"Unknown lr_scheduler.type '{sched_type}'. Use 'none', 'plateau', or 'cosine_warmup'."
    )


def _format_optimizer_lrs(optimizer) -> str:
    parts = []
    for i, group in enumerate(optimizer.param_groups):
        label = group.get('name', str(i))
        parts.append(f"{label}={group['lr']:.6e}")
    return ', '.join(parts)


def _early_stopping_config(train_config: dict | None) -> dict:
    defaults = {
        'patience': 35,
        'min_epochs': 20,
        'min_delta': 0.002,
        'ema_alpha': 0.25,
    }
    if not train_config:
        return defaults
    es = train_config.get('early_stopping', {})
    return {
        'patience': int(es.get('patience', defaults['patience'])),
        'min_epochs': int(es.get('min_epochs', defaults['min_epochs'])),
        'min_delta': float(es.get('min_delta', defaults['min_delta'])),
        'ema_alpha': float(es.get('ema_alpha', defaults['ema_alpha'])),
    }


def _resolve_train_config(config: dict | None) -> dict | None:
    """Return confs['train'], letting a top-level 'grad_norm' block override
    train.loss.grad_norm so GradNorm can be configured at either location."""
    if not config:
        return None
    train_cfg = dict(config.get('train') or {})
    if 'grad_norm' in config:
        loss_cfg = dict(train_cfg.get('loss') or {})
        loss_cfg.setdefault('grad_norm', config['grad_norm'])
        train_cfg['loss'] = loss_cfg
    return train_cfg


def train_evaluate_and_save_models(
    model: QDST,
    context: torch.Tensor,
    outputs: dict[str, torch.Tensor],
    save_dir: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    val_split: float,
    test_split: float,
    random_state: int,
    use_scaling: bool,
    use_lr_scheduler: bool,
    config: dict = None,
    n_dots: int = None,
    imgs: torch.Tensor = None,
    cache_path: str = None,
    npz_paths=None,
    dataloader_num_workers: int = 4,
    dataloader_timeout: float = 120.0,
    dataset_size: int = None,
    input_shape=None,
    num_cuts: int = None,
    parent_ids=None,
    carve_cut_ids=None,
    node_coords=None,
):
    """Train, evaluate, and save a QDST model."""
    print("\n\n--------- START TRAINING ---------")
    task_names = list(model.tasks_cfg.keys())
    trained_model, history, test_loader, stats_dict, split_metrics = train_model(
        model=model,
        imgs=imgs,
        context=context,
        outputs=outputs,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        val_split=val_split,
        test_split=test_split,
        random_state=random_state,
        use_scaling=use_scaling,
        use_lr_scheduler=use_lr_scheduler,
        train_config=_resolve_train_config(config),
        n_dots=n_dots,
        cache_path=cache_path,
        npz_paths=npz_paths,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_timeout=dataloader_timeout,
        num_cuts=num_cuts,
        parent_ids=parent_ids,
        carve_cut_ids=carve_cut_ids,
        node_coords=node_coords,
    )

    test_loss, test_per_task, predictions, branch_weights = evaluate_model(
        trained_model,
        test_loader,
        model.tasks_cfg,
        task_names,
        n_dots=n_dots,
        return_attention=True,
    )
    split_metrics['test'] = {
        name: regression_metrics(test_per_task[name]['targets'], test_per_task[name]['preds'])
        for name in task_names
    }

    print(f"Evaluation: Test Loss: {test_loss:.5f}")
    for name in task_names:
        print(f"  {name}: MSE={test_per_task[name]['mse']:.5f}")
    print_split_metrics(split_metrics, task_names=task_names)

    if n_dots is None:
        n_dots = getattr(trained_model, 'n_dots', None)

    save_dir = os.path.join(save_dir, f'{model.name}_{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}')
    u.ensure_dir_exists(save_dir)

    model_path = os.path.join(save_dir, f"{model.name}.pth")
    save_model_weights(trained_model, model_path)

    branch_model = 'N/A'
    base_model = 'N/A'
    dropout = 'N/A'
    custom_head = 'N/A'
    head_layers = []

    try:
        encoder = model.encoder
        if hasattr(encoder, 'base_model'):
            model_type = type(encoder.base_model).__name__.lower()
            branch_model = model_type if 'resnet' in model_type else str(model_type)
            base_model = branch_model
        elif hasattr(encoder, 'conv_layers'):
            branch_model = 'cnn'
            base_model = 'cnn'
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                dropout = float(module.p)
                break
        if hasattr(model, "decoders") and model.decoders:
            first_decoder = next(iter(model.decoders.values()))
            head_layers = [
                int(layer.out_features) for layer in first_decoder.node_mlp
                if isinstance(layer, nn.Linear)
            ]
        if head_layers:
            custom_head = str(head_layers[:-1])
    except Exception:
        pass

    if input_shape is None and imgs is not None:
        input_shape = list(imgs.shape[1:])
    elif input_shape is None:
        input_shape = [0]
    if dataset_size is None:
        dataset_size = len(imgs) if imgs is not None else len(context)

    task_output_shapes = {
        name: list(outputs[name].shape[1:]) for name in task_names
    }

    result = {
        'input_shape': input_shape,
        'task_output_shapes': task_output_shapes,
        'tasks': task_names,
        'dataset_size': dataset_size,
        'n_dots': n_dots,
        'config': {
            'params': {
                'name': model.name,
                'base_model': base_model,
                'branch_model': branch_model,
                'custom_head': custom_head,
                'dropout': dropout,
            }
        },
        'train_params': {
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
            'val_split': val_split,
            'test_split': test_split,
            'random_state': random_state,
            'init_weights': None,
            'use_scaling': use_scaling,
            'stats_dict': stats_dict,
        },
        'history': {k: v for k, v in history.items() if k != 'L2 norm'},
        'test_loss': float(test_loss),
        'test_per_task_mse': {name: float(test_per_task[name]['mse']) for name in task_names},
        'metrics_all_splits': {
            split: {
                task: {k: float(v) for k, v in metrics.items()}
                for task, metrics in split_data.items()
            }
            for split, split_data in split_metrics.items()
        },
    }

    plot_learning_curves(history, result, save_dir, task_names=task_names)
    # TODO: plot_learning_curves_per_task()
    plot_per_element_learning_curves(history, result, save_dir, n_dots=n_dots)

    save_results_and_history(result, history, predictions, save_dir, config=config, branch_weights=branch_weights)
    save_model(trained_model, save_dir, model.name)

    return result


def train_model(
    model: QDST,
    context: torch.Tensor,
    outputs: dict[str, torch.Tensor],
    batch_size: int = 32,
    epochs: int = 100,
    learning_rate: float = 0.001,
    val_split: float = 0.2,
    test_split: float = 0.1,
    random_state: int = 42,
    init_weights: str = None,
    criterion: nn.Module = nn.MSELoss(),
    device: torch.device = DEVICE,
    use_scaling: bool = False,
    use_lr_scheduler: bool = False,
    train_config: dict = None,
    n_dots: int = None,
    imgs: torch.Tensor = None,
    cache_path: str = None,
    npz_paths: list[str] = None,
    dataloader_num_workers: int = 4,
    dataloader_timeout: float = 120.0,
    num_cuts: int = None,
    parent_ids=None,
    carve_cut_ids=None,
    node_coords=None,
):
    '''Train a QDST model on multitask dict targets.'''
    model = model.to(device)
    tasks_cfg = model.tasks_cfg
    task_names = list(tasks_cfg.keys())
    loss_cfg = (train_config or {}).get('loss', {})
    normalize_by_task_dim = loss_cfg.get('normalize_by_task_dim', False)
    gn_cfg = grad_norm_config(train_config)
    use_grad_norm = gn_cfg['enabled'] and len(task_names) > 1
    grad_norm_balancer = None
    gn_freeze_epochs = 0
    if gn_cfg['enabled'] and len(task_names) < 2:
        print('GradNorm: disabled (requires at least two tasks)')
    elif use_grad_norm:
        if gn_cfg['freeze_warmup'] and _resolve_scheduler_type(train_config, use_lr_scheduler) == 'cosine_warmup':
            gn_freeze_epochs = int((train_config or {}).get('lr_scheduler', {}).get('warmup_epochs', 5))
        grad_norm_balancer = GradNormBalancer(
            task_names,
            alpha=gn_cfg['alpha'],
            weight_lr=gn_cfg['weight_lr'],
            device=device,
            update_interval=gn_cfg['update_interval'],
            shared_parameters_mode=gn_cfg['shared_parameters'],
            meta_grad_clip=gn_cfg['meta_grad_clip'],
            freeze_epochs=gn_freeze_epochs,
        )
        grad_norm_balancer.bind_model(model)

    if n_dots is None:
        n_dots = u.infer_n_dots_from_outputs(outputs)
    model.n_dots = n_dots

    img_cut_mask_cfg = u.resolve_img_cut_mask_cfg(train_config)
    img_size = u.resolve_img_size_cfg(train_config)
    train_loader, val_loader, test_loader, dict_norms = divide_dataset(
        context, outputs, batch_size, val_split, test_split, random_state, device, use_scaling,
        imgs=imgs, cache_path=cache_path, npz_paths=npz_paths, dataloader_num_workers=dataloader_num_workers,
        dataloader_timeout=dataloader_timeout, num_cuts=num_cuts,
        img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
        parent_ids=parent_ids, carve_cut_ids=carve_cut_ids,
        node_coords=node_coords,
    )

    optimizer = build_qdst_optimizer(model, learning_rate, train_config)
    lr_scheduler, scheduler_type = build_lr_scheduler(
        optimizer, epochs, train_config, use_lr_scheduler)

    disc_enabled = bool((train_config or {}).get('optimizer', {})
                        .get('discriminative_lr', {}).get('enabled', False))
    es_cfg = _early_stopping_config(train_config)
    print(
        f"Optimizer: AdamW (discriminative_lr={disc_enabled}), "
        f"scheduler={scheduler_type}, "
        f"early_stopping(patience={es_cfg['patience']}, min_epochs={es_cfg['min_epochs']})"
    )
    if use_grad_norm:
        print(
            f"GradNorm: enabled (alpha={gn_cfg['alpha']}, weight_lr={gn_cfg['weight_lr']}, "
            f"update_interval={gn_cfg['update_interval']}, "
            f"shared_parameters={gn_cfg['shared_parameters']}, "
            f"meta_grad_clip={gn_cfg['meta_grad_clip']}, softplus_weights=True, "
            f"freeze_epochs={gn_freeze_epochs})"
        )
    else:
        print("GradNorm: disabled (standard weighted sum of task losses)")
    print(f"Initial LRs: {_format_optimizer_lrs(optimizer)}")

    diag = QDSTDiagnostics(model) if diagnostics_enabled(train_config) else None
    if diag is not None:
        print("Diagnostics: activation stats, grad norms, attention entropy (per epoch)")

    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    ema_alpha = es_cfg['ema_alpha']
    min_delta = es_cfg['min_delta']
    min_epochs_before_stopping = es_cfg['min_epochs']
    early_stop_patience = es_cfg['patience']

    best_val_loss_ema = float('inf')
    val_loss_ema = None

    history = {
        'train_losses': [],
        'val_losses': [],
        'L2 norm': [],
        'per_task': {
            name: {
                'train_loss': [], 'val_loss': [],
                'train_mse': [], 'val_mse': [],
                'vec_train_mse': [], 'vec_val_mse': [],
            }
            for name in task_names
        },
    }
    if diag is not None:
        history['diagnostics'] = []
    if use_grad_norm:
        history['grad_norm_weights'] = []

    # If we're continuing training, load the previous history
    extended_history = history.copy()
    if init_weights:
        history_path = os.path.join(os.path.dirname(init_weights), 'results.json')
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                prev_history = json.load(f)['history']
            for key in history:
                extended_history[key] = prev_history.get(key, [])

            print(f"Last epoch: Tr. Loss: {extended_history['train_losses'][-1]:.5f}, Val. Loss: {extended_history['val_losses'][-1]:.5f}")

    for epoch in range(epochs):
        model.train()
        if use_grad_norm:
            grad_norm_balancer.set_epoch(epoch)

        train_loss = 0.0
        total_train_samples = 0
        epoch_task_loss_sum = {name: 0.0 for name in task_names}
        per_task_outputs = {name: [] for name in task_names}
        per_task_targets = {name: [] for name in task_names}

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            imgs_batch, context_batch, targets, coords_batch = unpack_qdst_batch(batch)
            imgs_batch = imgs_batch.to(device)
            context_batch = context_batch.to(device)
            targets = _targets_to_device(targets, device)
            if coords_batch is not None:
                coords_batch = coords_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = run_model_forward(
                model, imgs_batch, context_batch, tasks=task_names,
                n_dots=n_dots, node_coords=coords_batch,
            )
            task_loss_tensors = compute_task_losses(
                criterion, preds, targets, normalize_by_task_dim,
            )
            if use_grad_norm:
                loss, task_losses = grad_norm_balancer.compute_weighted_loss(
                    model, task_loss_tensors,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
            else:
                loss, task_losses = calculate_loss(
                    criterion, preds, targets, tasks_cfg, normalize_by_task_dim,
                )
                loss.backward()
            if diag is not None:
                diag.collect_grad_norms(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = imgs_batch.shape[0]
            train_loss += loss.item() * batch_n
            total_train_samples += batch_n
            for name in task_names:
                epoch_task_loss_sum[name] += task_losses[name] * batch_n
                per_task_outputs[name].append(preds[name].detach().cpu().numpy())
                per_task_targets[name].append(targets[name].detach().cpu().numpy())

        avg_train_loss = train_loss / total_train_samples if total_train_samples > 0 else 0
        if use_grad_norm:
            history['grad_norm_weights'].append(grad_norm_balancer.weight_dict())
        history['train_losses'].append(avg_train_loss)

        for name in task_names:
            y_pred = np.concatenate(per_task_outputs[name], axis=0)
            y_true = np.concatenate(per_task_targets[name], axis=0)
            history['per_task'][name]['train_loss'].append(
                epoch_task_loss_sum[name] / total_train_samples if total_train_samples > 0 else 0.0
            )
            history['per_task'][name]['train_mse'].append(mean_squared_error(y_true, y_pred))
            history['per_task'][name]['vec_train_mse'].append(compute_per_element_mse(y_true, y_pred))

        val_loss, val_per_task, _, _ = evaluate_model(
            model, val_loader, tasks_cfg, task_names,
            criterion=criterion, normalize_by_task_dim=normalize_by_task_dim,
            n_dots=n_dots, device=device,
        )
        history['val_losses'].append(val_loss)
        for name in task_names:
            history['per_task'][name]['val_loss'].append(val_per_task[name]['loss'])
            history['per_task'][name]['val_mse'].append(val_per_task[name]['mse'])
            history['per_task'][name]['vec_val_mse'].append(val_per_task[name]['vec_mse'])

        if diag is not None:
            history['diagnostics'].append(diag.epoch_summary())

        # Update EMA-smoothed validation loss (used for early stopping + scheduler)
        if val_loss_ema is None:
            val_loss_ema = float(val_loss)
        else:
            val_loss_ema = ema_alpha * float(val_loss) + (1.0 - ema_alpha) * val_loss_ema

        # Checkpoint the best model by the minimum *raw* validation loss.
        if val_loss < best_val_loss:
            best_val_loss = float(val_loss)
            best_model_state = copy.deepcopy(model.state_dict())

        # Early stopping decision (based on EMA-smoothed validation loss)
        # Require a meaningful improvement (min_delta) to reset patience.
        improved_by_min_delta = val_loss_ema < (best_val_loss_ema - min_delta)
        if val_loss_ema < best_val_loss_ema and improved_by_min_delta:
            best_val_loss_ema = val_loss_ema
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) >= min_epochs_before_stopping and patience_counter >= early_stop_patience:
            print(
                f"Early stopping triggered at epoch {epoch+1} "
                f"(best raw Val. Loss: {best_val_loss:.5f}, best EMA Val. Loss: {best_val_loss_ema:.5f})"
            )
            break

        if lr_scheduler is not None:
            if scheduler_type == 'plateau':
                lr_scheduler.step(val_loss_ema)
            else:
                lr_scheduler.step()

        task_loss_str = ', '.join(
            f"{name}={history['per_task'][name]['val_loss'][-1]:.4f}" for name in task_names
        )
        gn_str = ''
        if use_grad_norm and history['grad_norm_weights']:
            gn_str = ', GN_w=' + ', '.join(
                f"{name}={history['grad_norm_weights'][-1][name]:.3f}" for name in task_names
            )
        print(
            f"Epoch {epoch+1}/{epochs}: Tr. Loss: {avg_train_loss:.5f}, "
            f"Val. Loss: {val_loss:.5f} ({task_loss_str}), "
            f"LR: {_format_optimizer_lrs(optimizer)}{gn_str}"
        )
        print(f"{'':<6} Train-Val Gap: {abs(avg_train_loss - val_loss):.6f}")
        # for name in task_names:
        #     print(f"{'':<8} -{name}:")
        #     print(f"{'':<8} Vect. Train MSE: {( [round(val, 3) for val in history['per_task'][name]['vec_train_mse'][-1]])}")
        #     print(f"{'':<8} Vect. Val MSE: {( [round(val, 3, dtype=np.float32) for val in history['per_task'][name]['vec_val_mse'][-1]])}")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    if diag is not None:
        diag.remove()

    split_metrics = {}
    for split, loader in (('train', train_loader), ('val', val_loader)):
        split_metrics[split] = collect_performance_metrics(
            model, loader, task_names, n_dots=n_dots, device=device, desc=f"Metrics ({split})")

    return model, history, test_loader, dict_norms, split_metrics


def evaluate_model(
    model,
    dataloader,
    tasks_cfg,
    task_names,
    criterion=nn.MSELoss(),
    normalize_by_task_dim=True,
    n_dots=None,
    device=None,
    return_attention=False,
):
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    total_loss = 0.0
    total_samples = 0
    per_task_outputs = {name: [] for name in task_names}
    per_task_targets = {name: [] for name in task_names}
    per_task_loss_sum = {name: 0.0 for name in task_names}
    branch_weights_list = []
    predictions = []

    with torch.no_grad():
        for batch in dataloader:
            imgs_batch, context_batch, targets, coords_batch = unpack_qdst_batch(batch)
            imgs_batch = imgs_batch.to(device)
            context_batch = context_batch.to(device)
            targets = _targets_to_device(targets, device)
            if coords_batch is not None:
                coords_batch = coords_batch.to(device)

            if return_attention:
                outputs, branch_weights_batch = run_model_forward(
                    model, imgs_batch, context_batch, tasks=task_names,
                    n_dots=n_dots, node_coords=coords_batch, return_attention=True,
                )
            else:
                outputs = run_model_forward(
                    model, imgs_batch, context_batch, tasks=task_names,
                    n_dots=n_dots, node_coords=coords_batch,
                )
                branch_weights_batch = None

            if branch_weights_batch is not None:
                branch_weights_list.append(branch_weights_batch.cpu().numpy())

            loss, task_losses = calculate_loss(
                criterion, outputs, targets, tasks_cfg, normalize_by_task_dim,
            )
            batch_n = imgs_batch.shape[0]
            total_loss += loss.item() * batch_n
            total_samples += batch_n

            pred_dict = {name: outputs[name].cpu().numpy() for name in task_names}
            tgt_dict = {name: targets[name].cpu().numpy() for name in task_names}
            predictions.append([imgs_batch.cpu().numpy(), tgt_dict, pred_dict])

            for name in task_names:
                per_task_loss_sum[name] += task_losses[name] * batch_n
                per_task_outputs[name].append(outputs[name].cpu().numpy())
                per_task_targets[name].append(targets[name].cpu().numpy())

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    per_task = {}
    for name in task_names:
        y_pred = np.concatenate(per_task_outputs[name], axis=0)
        y_true = np.concatenate(per_task_targets[name], axis=0)
        per_task[name] = {
            'loss': per_task_loss_sum[name] / total_samples if total_samples > 0 else 0.0,
            'mse': mean_squared_error(y_true, y_pred),
            'vec_mse': compute_per_element_mse(y_true, y_pred),
            'preds': y_pred,
            'targets': y_true,
        }

    branch_weights = np.concatenate(branch_weights_list, axis=0) if branch_weights_list else None
    return avg_loss, per_task, predictions, branch_weights

def regression_metrics(y_true, y_pred) -> dict:
    """Compute MSE, MAE, and R2 from target/prediction arrays."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        'MSE': mean_squared_error(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred),
    }


def print_split_metrics(split_metrics: dict, task_names: list[str] = None, title: str = "Performance metrics (MSE / MAE / R2)"):
    """Print MSE, MAE, and R2 for train, val, and test in a compact table."""
    print(f"\n{'-' * 64}")
    print(title)
    print(f"{'-' * 64}")
    print(f"{'split':<12} {'task':<10} {'MSE':>12} {'MAE':>12} {'R2':>12}")
    for split in ('train', 'val', 'test'):
        if split not in split_metrics:
            continue
        split_data = split_metrics[split]
        if isinstance(split_data, dict) and 'MSE' in split_data:
            m = split_data
            print(f"{split:<12} {'-':<10} {m['MSE']:12.6f} {m['MAE']:12.6f} {m['R2']:12.6f}")
            continue
        for task_name, m in split_data.items():
            print(f"{split:<12} {task_name:<10} {m['MSE']:12.6f} {m['MAE']:12.6f} {m['R2']:12.6f}")
    print(f"{'-' * 64}\n")


def collect_performance_metrics(
    model: QDST,
    loader,
    task_names: list[str],
    n_dots=None,
    device=DEVICE,
    desc="Evaluating",
):
    _, per_task, _, _ = evaluate_model(
        model, loader, model.tasks_cfg, task_names, n_dots=n_dots, device=device,
    )
    return {
        name: regression_metrics(per_task[name]['targets'], per_task[name]['preds'])
        for name in task_names
    }

def compute_per_element_mse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-output-dimension mean squared error, shape (d,)."""
    return np.mean((y_true - y_pred) ** 2, axis=0)

def _output_element_positions(output_dim: int, task: str, n_dots: int = None):
    """Return grid size and (row, col, label) for each flattened output element."""
    if task in ("tc_meV", "E_c"):
        if n_dots is None:
            n_dots = u.infer_n_dots(output_dim, task)
        k = 1 if task == "tc_meV" else 0
        tri_i, tri_j = np.triu_indices(n_dots, k=k)
        elements = [
            (int(tri_i[k]), int(tri_j[k]), f'({tri_i[k]},{tri_j[k]})')
            for k in range(output_dim)
        ]
        return n_dots, n_dots, elements, 'upper_triangle'

    n = int(np.sqrt(output_dim))
    if n * n == output_dim:
        elements = [
            (k // n, k % n, f'({k // n},{k % n})')
            for k in range(output_dim)
        ]
        return n, n, elements, 'full_matrix'

    ncols = int(np.ceil(np.sqrt(output_dim)))
    nrows = int(np.ceil(output_dim / ncols))
    elements = [
        (k // ncols, k % ncols, str(k))
        for k in range(output_dim)
    ]
    return nrows, ncols, elements, 'flat'

def concordance_correlation_coef(targets: np.array, outputs: np.array):
    """
    Calculate the concordance correlation coefficient (CCC) between true and predicted values.

    Args:
        targets (np.array): True values, shape (N, d).
        outputs (np.array): Predicted values, shape (N, d).

    Returns:
        ccc (np.array): Concordance correlation coefficient for each dimension.
    """
    mean_true = np.mean(targets, axis=0)
    mean_pred = np.mean(outputs, axis=0)
    var_true = np.var(targets, axis=0)
    var_pred = np.var(outputs, axis=0)
    covariance = np.mean((targets - mean_true) * (outputs - mean_pred), axis=0)

    numerator = 2 * covariance
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    return numerator / denominator
# ----------------------------- Plotting
def plot_learning_curves(history, result, save_dir, task_names=None):
    u.ensure_dir_exists(save_dir)
    task_names = task_names or result.get('tasks', [])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history['train_losses'], label='Train Loss')
    axes[0].plot(history['val_losses'], label='Validation Loss')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Weighted Loss')
    axes[0].set_title('Loss vs. Epochs')
    axes[0].legend(fontsize=12)

    if task_names and history.get('per_task'):
        for name in task_names:
            axes[1].plot(history['per_task'][name]['train_mse'], label=f'{name} train')
            axes[1].plot(history['per_task'][name]['val_mse'], linestyle='--', label=f'{name} val')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('MSE')
    axes[1].set_title('Per-Task MSE vs. Epochs')
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'learning_curves.png'))
    plt.close()

def plot_per_element_learning_curves(history, result, save_dir, n_dots=None):
    """Plot train/val per-element MSE curves for each task."""
    task_names = result.get('tasks', [])
    per_task = history.get('per_task', {})
    if not task_names or not per_task:
        return

    u.ensure_dir_exists(save_dir)
    for task in task_names:
        task_hist = per_task.get(task)
        if not task_hist or not task_hist.get('vec_train_mse'):
            continue

        output_dim = len(task_hist['vec_train_mse'][0])
        if n_dots is None:
            n_dots = result.get('n_dots')
        if n_dots is None and not u.is_vector_task(task):
            n_dots = u.infer_n_dots(output_dim, task)

        nrows, ncols, elements, layout = _output_element_positions(output_dim, task, n_dots)
        epochs = np.arange(1, len(task_hist['vec_train_mse']) + 1)
        train_mse = np.array(task_hist['vec_train_mse'])
        val_mse = np.array(task_hist['vec_val_mse'])

        fig, axes = plt.subplots(
            nrows, ncols, figsize=(3.2 * ncols, 2.8 * nrows), squeeze=False)
        for k, (row, col, label) in enumerate(elements):
            ax = axes[row, col]
            ax.plot(epochs, train_mse[:, k], label='Train', linewidth=1.5)
            ax.plot(epochs, val_mse[:, k], label='Val', linewidth=1.5)
            ax.set_title(f'Element {label}', fontsize=10, fontweight='bold')
            ax.set_xlabel('Epoch', fontsize=8)
            ax.set_ylabel('MSE', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3, linestyle='--')
            if k == 0:
                ax.legend(fontsize=7)

        if layout == 'upper_triangle':
            for i in range(nrows):
                for j in range(ncols):
                    if j < i:
                        axes[i, j].set_visible(False)
        elif layout == 'flat':
            for k in range(output_dim, nrows * ncols):
                axes.flat[k].set_visible(False)

        fig.suptitle(f'{task}: Per-Element MSE vs. Epoch', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(
            os.path.join(save_dir, f'learning_curves_per_element_mse_{task}.png'),
            dpi=150, bbox_inches='tight')
        plt.close()

# TODO: Add save_outliers
def plot_l2_norm_polar(targets, outputs, save_dir, epsilon, num_groups=6, num_points=None, save_outliers=True):
    """
    Create two plots in polar coordinates with points as distances between
    the origin and the L2 norm of the difference of targets and outputs.
    The first plot will have concentric circles at integer radii and no angle labels.
    Colors and shapes represent distance groups from the origin based on epsilon.
    The second plot will have the intrested 5 groups.
    Optionally save outliers to HDF5 file.

    Args:
        targets (np.array): The true values.
        outputs (np.array): The predicted values from the model.
        save_dir (str): Directory to save the plot.
        epsilon (float): The epsilon value used for grouping.
        num_points (int, optional): Number of points to plot. If None, all points are plotted.

    Returns:
        None
    """
    u.ensure_dir_exists(save_dir)
    
    # Calculate L2 norms
    l2_norms = np.linalg.norm(targets - outputs, axis=1)
    
    # Sample points if specified
    if num_points is not None and num_points < len(l2_norms):
        indices = np.random.choice(len(l2_norms), num_points, replace=False)
        l2_norms = l2_norms[indices]
    else:
        num_points = len(l2_norms)
    
    # Create angles for each point
    theta = np.linspace(0, 2*np.pi, num_points, endpoint=False)
    
    # Plot 1: Custom ranges or epsilon-based
    fig1, ax1 = plt.subplots(figsize=(16, 14), subplot_kw=dict(projection='polar'))
    
    # Define color groups and shapes based on epsilon
    color_groups = np.minimum(np.floor(l2_norms / epsilon), 5)  # 6 groups (0 to 5)
    shapes = ['o', 's', '^', 'D', 'p', '*']
    colors = plt.cm.viridis(np.linspace(0, 1, 6))
    
    # Calculate percentages for each L2 range
    percentages = [np.sum(color_groups == i) / len(color_groups) * 100 for i in range(6)]
    
    # Plot the points
    for i in range(num_groups):
        mask = color_groups == i
        if i < 5:
            label = f'{i*epsilon:.2f} ≤ L2 < {(i+1)*epsilon:.2f} ({percentages[i]:.1f}%)'
        else:
            label = f'L2 ≥ {5*epsilon:.2f} ({percentages[i]:.1f}%)'
        ax1.scatter(theta[mask], l2_norms[mask], c=[colors[i]], marker=shapes[i], label=label, alpha=0.8)
    
    # Set the rmax to be the ceiling of the max L2 norm
    rmax = np.ceil(np.max(l2_norms))
    ax1.set_rmax(rmax)
    
    # Set the rticks to be multiples of epsilon
    if num_groups > 5:
        rticks = np.concatenate([
            np.arange(0, min(5*epsilon, rmax), epsilon),
            np.arange(5*epsilon, rmax + epsilon, max(epsilon, 2))
        ])
        # Set the rmax to be the ceiling of the max L2 norm
        rmax = np.ceil(np.max(l2_norms))
        ax1.set_rmax(rmax)
    else:
        rticks = np.arange(0, (num_groups+1)*epsilon, epsilon)
        ax1.set_rmax(rticks[-1])

    rticks = np.unique(rticks)  # Remove any duplicates
    ax1.set_rticks(rticks)
    
    # Remove the angle labels
    ax1.set_xticklabels([])
    
    # Add labels and title
    ax1.set_title(f"L2 Norm of Target-Output Difference\n(ε={epsilon:.2f}, {num_points} points)", fontsize=22)
    
    # Add legend for shapes and colors
    legend = ax1.legend(loc='center left', bbox_to_anchor=(1.05, 0.5), title="L2 Norm Groups", fontsize=18)
    plt.setp(legend.get_title(), fontsize=16)
    
    # Adjust layout manually
    plt.subplots_adjust(right=0.75, bottom=0.05, top=0.95)
    
    # Save the plot
    plt.savefig(os.path.join(save_dir, f'l2_norm_polar_plot_{num_groups}_groups.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"L2 norm polar plot saved in {save_dir}")


# ----------------------------- SAVES
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, torch.nn.modules.loss._Loss):
            return obj.__class__.__name__
        return super(NumpyEncoder, self).default(obj)

def save_results_and_history(result, history, predictions, save_dir, config=None, branch_weights=None):
    u.ensure_dir_exists(save_dir)

    inputs_array = np.concatenate([p[0] for p in predictions])
    task_names = result.get('tasks', [])
    targets_by_task = {
        name: np.concatenate([p[1][name] for p in predictions])
        for name in task_names
    }
    outputs_by_task = {
        name: np.concatenate([p[2][name] for p in predictions])
        for name in task_names
    }

    with h5py.File(os.path.join(save_dir, 'results_and_history.h5'), 'w') as f:
        metrics_group = f.create_group('metrics')
        metrics_group.create_dataset('test_loss', data=result['test_loss'])
        for task_name, mse in result.get('test_per_task_mse', {}).items():
            metrics_group.create_dataset(f'test_mse_{task_name}', data=mse)
        for split, split_metrics in result['metrics_all_splits'].items():
            split_group = metrics_group.create_group(split)
            for task_name, task_metrics in split_metrics.items():
                task_group = split_group.create_group(task_name)
                for k, v in task_metrics.items():
                    task_group.create_dataset(k, data=v)

        meta_group = f.create_group('meta')
        meta_group.create_dataset('input_shape', data=np.array(result['input_shape'], dtype=np.int64))
        for task_name, shape in result['task_output_shapes'].items():
            meta_group.create_dataset(
                f'output_shape_{task_name}', data=np.array(shape, dtype=np.int64)
            )
        meta_group.create_dataset('dataset_size', data=result['dataset_size'])
        string_dtype = h5py.string_dtype(encoding='utf-8')
        for i, task_name in enumerate(task_names):
            meta_group.create_dataset(f'task_{i}', data=task_name, dtype=string_dtype)

        params_cfg = result.get('config', {}).get('params', {})
        if 'name' in params_cfg:
            meta_group.create_dataset('model_name', data=params_cfg['name'], dtype=string_dtype)
        if 'base_model' in params_cfg:
            meta_group.create_dataset('base_model', data=str(params_cfg['base_model']), dtype=string_dtype)
        if 'branch_model' in params_cfg:
            meta_group.create_dataset('branch_model', data=str(params_cfg['branch_model']), dtype=string_dtype)
        if 'custom_head' in params_cfg:
            meta_group.create_dataset('custom_head', data=str(params_cfg['custom_head']), dtype=string_dtype)
        if 'dropout' in params_cfg and params_cfg['dropout'] != 'N/A':
            meta_group.create_dataset('dropout', data=float(params_cfg['dropout']))

        train_params = result.get('train_params', {})
        for key in ['batch_size', 'epochs', 'learning_rate', 'val_split', 'test_split', 'random_state']:
            if key in train_params and train_params[key] is not None:
                meta_group.create_dataset(key, data=train_params[key])

        history_group = f.create_group('history')
        json_dtype = h5py.string_dtype(encoding='utf-8')
        for k, v in history.items():
            if k in ('diagnostics', 'per_task', 'grad_norm_weights'):
                history_group.create_dataset(k, data=json.dumps(v, cls=NumpyEncoder), dtype=json_dtype)
            else:
                history_group.create_dataset(k, data=v)

        if config is not None:
            config_json_str = json.dumps(config, cls=NumpyEncoder)
            f.create_dataset('config_json', data=config_json_str, dtype=json_dtype)

        preds_group = f.create_group('predictions')
        preds_group.attrs['split'] = 'test'
        preds_group.create_dataset('inputs', data=inputs_array)
        for task_name in task_names:
            preds_group.create_dataset(f'targets_{task_name}', data=targets_by_task[task_name])
            preds_group.create_dataset(f'outputs_{task_name}', data=outputs_by_task[task_name])

        if branch_weights is not None:
            preds_group.create_dataset('branch_weights', data=branch_weights)

    with open(os.path.join(save_dir, 'results.json'), 'w') as f:
        json.dump(result, f, cls=NumpyEncoder, indent=2)

def save_model(model, save_dir, model_name):
    u.ensure_dir_exists(save_dir)
    # Save in PyTorch's native format
    torch.save(model.state_dict(), os.path.join(save_dir, f'{model_name}.pth'))

def save_model_weights(model, path):
    """
    Save the model weights to a file.
    
    Args:
        model (torch.nn.Module): The model to save.
        path (str): The path to save the model weights.
    """
    torch.save(model.state_dict(), path)
    print(f"Model weights saved to {path}")

def load_model_weights(model, path):
    """
    Load the model weights from a file.
    
    Args:
        model (torch.nn.Module): The model to load weights into.
        path (str): The path to load the model weights from.
    
    Returns:
        torch.nn.Module: The model with loaded weights.
    """
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


_QDST_COMPONENT_PREFIXES = {
    'encoder': ('encoder.',),
    'context_encoder': ('context_encoder.',),
    'branch_fusion': ('branch_fusion.',),
    'set_encoder': ('encoder_blocks.',),
    'pma': ('pma.',),
}
DEFAULT_PRETRAIN_COMPONENTS = list(_QDST_COMPONENT_PREFIXES.keys())


def load_qdst_components(model, path, components=None, freeze=False, map_location=None):
    """Load a subset of QDST weights; skip keys with shape mismatch."""
    components = components or DEFAULT_PRETRAIN_COMPONENTS
    prefixes = tuple(
        p for name in components
        for p in _QDST_COMPONENT_PREFIXES.get(name, ())
    )
    if not prefixes:
        raise ValueError(f"Unknown components: {components}")

    src = torch.load(path, map_location=map_location or 'cpu', weights_only=True)
    dst = model.state_dict()
    to_load, skipped = {}, []

    for k, v in src.items():
        if not k.startswith(prefixes):
            continue
        if k not in dst:
            skipped.append((k, 'missing in model'))
        elif dst[k].shape != v.shape:
            skipped.append((k, f'shape {tuple(v.shape)} -> {tuple(dst[k].shape)}'))
        else:
            to_load[k] = v

    missing, unexpected = model.load_state_dict(to_load, strict=False)
    print(f"Loaded {len(to_load)} tensors from {path} for {components}")
    if skipped:
        print(f"Skipped {len(skipped)} tensors (shape/key mismatch)")
    if freeze:
        for name, p in model.named_parameters():
            if name.startswith(prefixes):
                p.requires_grad = False

    return {'loaded': list(to_load), 'skipped': skipped, 'missing': missing, 'unexpected': unexpected}


def save_results_to_csv(results, filename='Results/model_results.csv'):
    """
    Save or update the results from train_evaluate_and_save_models function to a CSV file.
    
    Args:
        results (list): List of dictionaries containing model results.
        filename (str): Name of the CSV file to save/update.
    """
    u.ensure_dir_exists(os.path.dirname(filename))
    results_data = []
    for result in results:
        input_shape = result['input_shape']
        task_output_shapes = result['task_output_shapes']
        dataset_size = result['dataset_size']
        val_split = result['train_params']['val_split']
        test_split = result['train_params']['test_split']
        seed = result['train_params']['random_state']
        model_name = result['config']['params']['name']
        mode = f'MW-{result["n_dots"]}dots'
        base_model = result['config']['params'].get('base_model', 'N/A')
        init_weights = True if result['train_params']['init_weights'] is not None else False
        train_params = result['train_params']
        task_names = result['tasks']

        def _mean_metric(split: str, key: str) -> float:
            return float(np.mean([
                result['metrics_all_splits'][split][name][key] for name in task_names
            ]))

        results_data.append({
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'model_name': model_name,
            'base_model': base_model,
            'mode': mode,
            'tasks': ','.join(task_names),
            'input_shape': list(input_shape),
            'task_output_shapes': task_output_shapes,
            'dataset_size': dataset_size,
            'val_split': val_split,
            'test_split': test_split,
            'seed': seed,
            'init_weights': init_weights,
            'custom_head': result['config']['params'].get('custom_head', '[512, 256]'),
            'dropout': result['config']['params'].get('dropout', 'N/A'),
            'batch_size': train_params.get('batch_size', 'N/A'),
            'epochs': train_params.get('epochs', 'N/A'),
            'learning_rate': train_params.get('learning_rate', 'N/A'),
            'criterion': train_params.get('criterion', nn.MSELoss()),
            'MSE_test': _mean_metric('test', 'MSE'),
            'MAE_test': _mean_metric('test', 'MAE'),
            'R2_test': _mean_metric('test', 'R2'),
            'MSE_val': _mean_metric('val', 'MSE'),
            'MAE_val': _mean_metric('val', 'MAE'),
            'R2_val': _mean_metric('val', 'R2'),
            'MSE_train': _mean_metric('train', 'MSE'),
            'MAE_train': _mean_metric('train', 'MAE'),
            'R2_train': _mean_metric('train', 'R2'),
        })
    
    df = pd.DataFrame(results_data)
    
    if os.path.exists(filename):
        # If file exists, append without writing the header
        df.to_csv(filename, mode='a', header=False, index=False)
    else:
        # If file doesn't exist, write the header
        df.to_csv(filename, index=False)
    
    print(f"Results saved/updated in {filename}")


# ----------------------------- EVALUATION
def build_tasks_from_config(model_cfg: dict) -> dict[str, dict]:
    """Build a tasks dict from model config (``tasks`` block or legacy ``output_type``).

    Matrix tasks use MatrixDecoder (``head`` default ``matrix``). Vector tasks
    (e.g. ``v_offset``) use an MLP on ``z``; set ``"head": "mlp"`` (inferred for
    known vector task names) and optionally ``output_dim``.
    """
    if 'tasks' in model_cfg:
        tasks = {}
        for name, cfg in model_cfg['tasks'].items():
            head = cfg.get('head')
            if head is None:
                head = 'mlp' if u.is_vector_task(name) else 'matrix'
            entry = {
                'weight': cfg.get('weight', 1.0),
                'head': head,
            }
            if head == 'mlp':
                if 'output_dim' in cfg:
                    entry['output_dim'] = int(cfg['output_dim'])
            else:
                entry['symmetric_offdiag'] = cfg.get('symmetric_offdiag', False)
                # Off-diagonal-only targets (e.g. tc_meV) should set has_diagonal: false
                # so the unused node/diagonal path is not allocated.
                entry['has_diagonal'] = cfg.get('has_diagonal', True)
            tasks[name] = entry
        return tasks
    
    raise ValueError("model config must define 'tasks' or legacy 'output_type'")


def resolve_vector_output_dims(
    tasks_cfg: dict[str, dict],
    outputs: dict[str, torch.Tensor] | None = None,
    n_dots: int | None = None,
) -> dict[str, int]:
    """Resolve MLP head widths: data shapes > config output_dim > n_dots fallback."""
    dims = {}
    for name, cfg in tasks_cfg.items():
        if not u.is_vector_task(name, cfg):
            continue
        if outputs is not None and name in outputs:
            dims[name] = int(outputs[name].shape[1])
        elif cfg.get('output_dim') is not None:
            dims[name] = int(cfg['output_dim'])
        elif n_dots is not None:
            # 1-sensor systems: create_context drops sensor gate → Ng-1 == n_dots
            dims[name] = int(n_dots)
        else:
            raise ValueError(
                f"Vector task {name!r} needs output_dim in config, target tensors, or n_dots"
            )
    return dims


def build_qdst_from_config(
    confs: dict,
    n_dots: int = None,
    context_vector_size: int = None,
    vector_output_dims: dict[str, int] | None = None,
) -> tuple[QDST, int, dict[str, dict]]:
    """Build a QDST model from the nested config blocks in confs['model'].

    context_vector_size must be provided (typically inferred from create_context output).
    vector_output_dims maps MLP task names → output width (from create_outputs).
    """
    m = confs['model']
    tasks = build_tasks_from_config(m)

    if n_dots is None:
        n_dots = m.get('n_dots', None)

    resolved = resolve_vector_output_dims(tasks, n_dots=n_dots)
    if vector_output_dims:
        resolved.update({k: int(v) for k, v in vector_output_dims.items()})
    for name, dim in resolved.items():
        tasks[name]['output_dim'] = dim

    enc = m['image_encoder']
    ctx = m['context_encoder']
    fusion = m['branch_fusion']
    set_enc = m['set_encoder']
    decoder = m['decoder']
    pe = m.get('positional_encoding', {})

    branch_model = enc['type']
    pretrained = enc.get('pretrained', True)
    filters_per_layer = enc.get('filters_per_layer') or [16, 32, 64, 128]
    cnn_avgpool_size = tuple(enc.get('avgpool_size', [1,1])) # single token for img
    custom_cnn_layers = enc.get('custom_cnn_layers')
    if custom_cnn_layers is not None:
        custom_cnn_layers = [tuple(layer) for layer in custom_cnn_layers]

    context_embedding_dim = ctx.get('context_embedding_dim', 64)
    context_hidden_dims = ctx.get('hidden_dims')
    use_context = ctx.get('use_context', True)

    branch_prediction_head = fusion.get('hidden_dims')
    branch_embedding_dim = fusion.get('branch_embedding_dim', 256)

    encoder_type = set_enc.get('encoder_type', 'sab')
    num_sab_layers = set_enc.get('num_layers', 2)
    num_attention_heads = set_enc.get('num_heads', 4)
    num_inducing = set_enc.get('num_inducing', 16)
    attn_dropout = set_enc.get('attn_dropout', 0.1)
    num_seed_vectors = set_enc.get('num_seed_vectors', 1)

    decoder_hidden = tuple(decoder.get('hidden_dims', [256, 256]))
    decoder_mode = decoder.get('mode', 'pooled')

    pe_mode = pe.get('pe_mode', 'sinusoidal')
    pe_dim = pe.get('pe_dim', 32)
    coord_dim = pe.get('coord_dim', 1)
    input_pe_dim = pe.get('input_pe_dim')

    model = QDST(
        name=m['name'],
        tasks=tasks,
        branch_model=branch_model,
        custom_cnn_layers=custom_cnn_layers,
        pretrained=pretrained,
        filters_per_layer=filters_per_layer,
        dropout=m['dropout'],
        branch_prediction_head=branch_prediction_head,
        context_vector_size=context_vector_size,
        num_attention_heads=num_attention_heads,
        branch_embedding_dim=branch_embedding_dim,
        context_embedding_dim=context_embedding_dim,
        context_hidden_dims=context_hidden_dims,
        use_context=use_context,
        encoder_type=encoder_type,
        num_sab_layers=num_sab_layers,
        num_inducing=num_inducing,
        attn_dropout=attn_dropout,
        num_seed_vectors=num_seed_vectors,
        pe_mode=pe_mode,
        pe_dim=pe_dim,
        coord_dim=coord_dim,
        input_pe_dim=input_pe_dim,
        decoder_hidden=decoder_hidden,
        decoder_mode=decoder_mode,
        cnn_avgpool_size=cnn_avgpool_size,
    )

    model.tasks_cfg = tasks
    model.n_dots = n_dots
    return model, n_dots, tasks


def load_conv_weights(model, path):
    """
    Load only the convolutional layers' weights from a saved ResNet model.
    
    Args:
        model (torch.nn.Module): The model to load weights into
        path (str): Path to the saved model weights
    
    Returns:
        torch.nn.Module: Model with loaded convolutional weights
    """
    try:
        # Load state dict
        state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
        
        # Create new state dict with only conv layers
        new_state_dict = {}
        for name, param in state_dict.items():
            # Include conv layers, batch norm, and their related parameters
            if any(x in name for x in ['conv', 'bn', 'downsample']):
                if 'base_model' in name:
                    # For ResNet models, keep the base_model prefix
                    new_state_dict[name] = param
                else:
                    # For custom models, might need to add base_model prefix
                    new_name = f'base_model.{name}' if 'base_model' not in name else name
                    new_state_dict[new_name] = param
        
        # Load the filtered state dict
        missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
        
        print("Successfully loaded convolutional weights")
        print(f"Missing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")
        
        # Initialize the remaining layers with Xavier initialization
        for name, param in model.named_parameters():
            if name not in new_state_dict:
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
        
    except Exception as e:
        print(f"Error loading convolutional weights: {e}")
        print(f"Traceback: {traceback.format_exc()}")
        raise
    
    return model



def compute_laplacian_pe(adj, k=8, sign_flip=True):
    """
    Precompute Laplacian eigenvector positional encoding for one device graph.

    Call in your Dataset / collate_fn, not inside the model forward pass.

    Args:
        adj (np.ndarray | torch.Tensor): (N, N) adjacency matrix of the dot
            array. For a 2×M grid use build_grid_adj() below.
        k (int): number of eigenvectors to keep (becomes input_pe_dim).
        sign_flip (bool): randomly flip each eigenvector's sign — True during
            training (makes the model robust to sign ambiguity), False at
            inference once you have a fixed sign convention stored.

    Returns:
        torch.Tensor: (N, k) — one k-dim encoding per node.
    """
    import numpy as np
    if isinstance(adj, torch.Tensor):
        adj = adj.cpu().numpy()
    D = np.diag(adj.sum(axis=1))
    L = D - adj
    # eigh returns eigenvalues ascending; skip eigenvec 0 (constant, λ=0)
    _, vecs = np.linalg.eigh(L)          # (N, N)
    lap_pe = vecs[:, 1:k + 1]             # (N, k)
    if sign_flip:
        signs = np.random.choice([-1, 1], size=k)
        lap_pe = lap_pe * signs[None, :]
    return torch.from_numpy(lap_pe.astype(np.float32))


def build_grid_adj(rows=2, cols=4):
    """Nearest-neighbour adjacency matrix for a rows×cols quantum dot grid."""
    import numpy as np
    N = rows * cols
    A = np.zeros((N, N), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:  A[i, i + 1] = A[i + 1, i] = 1      # horizontal
            if r + 1 < rows:  A[i, i + cols] = A[i + cols, i] = 1  # vertical
    return A