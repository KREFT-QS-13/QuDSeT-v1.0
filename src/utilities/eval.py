"""Evaluate a saved QDST run, either on its own test split or on another dataset."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import r2_score

import src.utilities.model_utils as mu
import src.utilities.plots_utils as pu
import src.utilities.utils as u
from src.utilities.dataset import (
    FolderQDSTDataset,
    LazyQDSTDataset,
    make_qdst_dataloader,
)


def _resolve_run_paths(
    run_dir: str | Path, *, require_weights: bool = True,
) -> tuple[Path, Path | None, Path, Path | None]:
    """Locate results.json, results_and_history.h5 and weights for a run.

    ``run_dir`` may also point straight at a ``results_and_history.h5`` file.
    The h5 is the only hard requirement; weights are needed for a forward pass,
    and results.json is optional (older runs predate it).
    """
    run_dir = Path(run_dir)
    if run_dir.is_file() and run_dir.suffix == ".h5":
        h5_path = run_dir
        run_dir = run_dir.parent
    else:
        h5_path = run_dir / "results_and_history.h5"
    if not h5_path.exists():
        raise FileNotFoundError(f"Missing results_and_history.h5 in {run_dir}")

    results_json = run_dir / "results.json"
    if not results_json.exists():
        results_json = None

    pths = list(run_dir.glob("*.pth"))
    if not pths and require_weights:
        raise FileNotFoundError(f"No .pth weights in {run_dir}")
    weights_path = None
    if pths:
        weights_path = pths[0] if len(pths) == 1 else max(pths, key=lambda p: p.stat().st_mtime)
    return run_dir, results_json, h5_path, weights_path


def load_run_metadata(run_dir: str | Path, *, require_weights: bool = True) -> dict:
    """Load results.json + full training config from results_and_history.h5.

    For runs without results.json, tasks and scaling settings fall back to the
    training config stored in the h5; ``stats_dict`` is then unavailable, so
    rescaling to the original range is not possible.
    """
    run_dir, results_json, h5_path, weights_path = _resolve_run_paths(
        run_dir, require_weights=require_weights,
    )
    results = {}
    if results_json is not None:
        with open(results_json) as f:
            results = json.load(f)
    with h5py.File(h5_path, "r") as f:
        confs = json.loads(f["config_json"][()])

    train_params = results.get("train_params", {})
    model_cfg = confs.get("model", {})
    task_names = list(results["tasks"]) if "tasks" in results else pu.list_h5_prediction_tasks(h5_path)
    if not task_names:
        # Legacy single-task runs name their target via model.output_type.
        task_names = list(model_cfg.get("tasks") or [])
        if not task_names and "output_type" in model_cfg:
            task_names = [model_cfg["output_type"]]
    n_dots = results.get("n_dots") or model_cfg.get("n_dots")
    use_scaling = train_params.get("use_scaling", confs.get("train", {}).get("use_scaling", False))

    return {
        "run_dir": run_dir,
        "results_json": results_json,
        "h5_path": h5_path,
        "weights_path": weights_path,
        "results": results,
        "confs": confs,
        "n_dots": n_dots,
        "task_names": task_names,
        "stats_dict": train_params.get("stats_dict"),
        "use_scaling": bool(use_scaling),
    }


def load_model_from_run(
    run_dir: str | Path,
    context_vector_size: int,
    device: torch.device | None = None,
    meta: dict | None = None,
) -> dict:
    meta = meta or load_run_metadata(run_dir)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vector_output_dims = None
    shapes = (meta.get("results") or {}).get("task_output_shapes") or {}
    if shapes:
        tasks_preview = mu.build_tasks_from_config(meta["confs"]["model"])
        vector_output_dims = {}
        for name, cfg in tasks_preview.items():
            if not u.is_vector_task(name, cfg):
                continue
            shape = shapes.get(name)
            if shape is not None:
                vector_output_dims[name] = int(shape[0] if isinstance(shape, (list, tuple)) else shape)
        if not vector_output_dims:
            vector_output_dims = None
    model, n_dots, tasks_cfg = mu.build_qdst_from_config(
        meta["confs"],
        n_dots=meta["n_dots"],
        context_vector_size=context_vector_size,
        vector_output_dims=vector_output_dims,
    )
    state = torch.load(meta["weights_path"], map_location=device, weights_only=True)
    try:
        model.load_state_dict(state)
    except RuntimeError as err:
        if not any(k.startswith("decoders.") for k in state):
            raise RuntimeError(
                f"{Path(meta['weights_path']).name} predates the multi-task decoder layout "
                "(its decoder weights are not stored under 'decoders.<task>.'), so it cannot "
                "be loaded into the current QDST. Evaluate its stored test-split predictions "
                "instead: evaluate_checkpoint(run_dir) without dataset_path."
            ) from err
        raise
    model.to(device).eval()

    return {
        "model": model,
        "tasks_cfg": tasks_cfg,
        "task_names": meta["task_names"],
        "n_dots": n_dots,
        "stats_dict": meta["stats_dict"],
        "use_scaling": meta["use_scaling"],
        "device": device,
        "run_dir": meta["run_dir"],
        "weights_path": meta["weights_path"],
        "results": meta["results"],
        "confs": meta["confs"],
    }


def _task_target_stats(stats_dict: dict, task: str) -> dict:
    train_stats = stats_dict["outputs"][task]["train"]
    return {
        "median": np.asarray(train_stats["median"]),
        "iqr": np.asarray(train_stats["iqr"]),
    }


def _scale_outputs(outputs_raw: dict, stats_dict: dict, task_names: list[str]) -> dict:
    scaled = {}
    for task in task_names:
        fit = _task_target_stats(stats_dict, task)
        arr, _ = u.robust_scaling(outputs_raw[task].numpy(), fit, verbose=False)
        scaled[task] = torch.tensor(arr, dtype=torch.float32)
    return scaled


def _rescale_per_task(per_task: dict, stats_dict: dict, task_names: list[str]) -> dict:
    """Invert target transforms: robust scaling, then task-specific (expm1 for tc).

    Forward transform is log1p (tc only) then median/IQR. Inverse is the reverse
    order so values land in physical units (meV for ``tc_meV``).

    ``loss`` is left untouched: it is the scaled-space training objective and has
    no meaningful counterpart in the original range.
    """
    rescaled = {}
    for task in task_names:
        stats = _task_target_stats(stats_dict, task)
        entry = dict(per_task[task])
        targets = u.robust_scaling_reverse(per_task[task]["targets"], stats)
        preds = u.robust_scaling_reverse(per_task[task]["preds"], stats)
        if task == "tc_meV":
            targets = np.expm1(targets)
            preds = np.expm1(preds)
        entry["targets"] = targets
        entry["preds"] = preds
        entry["vec_mse"] = mu.compute_per_element_mse(entry["targets"], entry["preds"])
        entry["mse"] = float(np.mean(entry["vec_mse"]))
        rescaled[task] = entry
    return rescaled


def build_eval_loader(
    dataset_path: str,
    task_names: list[str],
    n_dots: int,
    stats_dict: dict | None,
    use_scaling: bool,
    *,
    n_samples: int | None = None,
    seed: int = 42,
    batch_size: int = 16,
    device: torch.device,
    num_workers: int = 0,
    img_cut_mask_cfg: dict | None = None,
    img_size: tuple[int, int] | None = None,
    no_offset: bool = False,
    size_inv: bool = False,
    num_cuts: int | None = None,
    use_geometry_pe: bool = False,
):
    """Build a DataLoader matching the training image path: ``signal_raw`` → ``prepare_model_images``.

    Prefers ``cached.h5`` / ``LazyQDSTDataset`` when the cache has trainable
    ``signal_raw`` (format 3 top-level or format 4 per datapoint); otherwise
    folder ``data.npz`` via ``FolderQDSTDataset``. Both use the same preprocess
    as training (robust per-cut norm + optional resize/mask).
    """
    import os

    cache_path = u.get_dataset_cache_path(dataset_path)
    opened = (
        u.open_dataset_cache(cache_path, num_workers=max(num_workers, 1))
        if os.path.isfile(cache_path) else None
    )
    if opened is not None:
        data = opened
        npz_paths = None
    else:
        data, _, _, _ = u.load_all_data(dataset_path, load_images=False)
        npz_paths = u.list_datapoint_npz_paths(dataset_path)

    context = u.create_context(data, no_offset=no_offset, size_inv=size_inv)  # (N, B, C)
    if num_cuts is not None:
        context = context[:, : int(num_cuts)]
    outputs_raw = u.create_outputs_multi(data, task_names, n_dots=n_dots)
    node_coords = u.create_node_coords(data, n_dots) if use_geometry_pe else None

    if use_scaling:
        if stats_dict is None:
            raise ValueError("use_scaling=True but stats_dict is missing from results.json")
        outputs = _scale_outputs(outputs_raw, stats_dict, task_names)
    else:
        outputs = {k: v.float() for k, v in outputs_raw.items()}

    n = len(context)
    if n_samples is not None and n_samples < n:
        rng = np.random.default_rng(seed)
        sample_idx = rng.choice(n, size=n_samples, replace=False)
    else:
        sample_idx = np.arange(n)

    ctx_s = context[sample_idx]
    out_s = {k: v[sample_idx] for k, v in outputs.items()}
    coords_s = node_coords[sample_idx] if node_coords is not None else None
    if opened is not None:
        dataset = LazyQDSTDataset(
            cache_path, sample_idx, ctx_s, out_s,
            num_cuts=num_cuts, img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
            node_coords=coords_s,
        )
    else:
        dataset = FolderQDSTDataset(
            npz_paths, sample_idx, ctx_s, out_s,
            num_cuts=num_cuts, img_cut_mask_cfg=img_cut_mask_cfg, img_size=img_size,
            node_coords=coords_s,
        )
    loader = make_qdst_dataloader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, device=device,
    )
    return loader, sample_idx, int(context.shape[-1])


def _per_task_entry(targets: np.ndarray, preds: np.ndarray, **extra) -> dict:
    """Same shape as the entries produced by ``mu.evaluate_model``."""
    vec_mse = mu.compute_per_element_mse(targets, preds)
    return {
        "targets": targets,
        "preds": preds,
        "vec_mse": vec_mse,
        "mse": float(np.mean(vec_mse)),
        **extra,
    }


def load_stored_test_predictions(
    run_dir: str | Path,
    task_names: list[str],
    *,
    verbose: bool = True,
) -> dict:
    """Read the test-split predictions saved during training from the run h5.

    Tasks missing from the h5 are skipped, so a task list from the run metadata
    can be passed as-is. Returns the same ``per_task`` structure as a forward
    pass, plus the test metrics logged during training.
    """
    h5_path = pu.resolve_h5_path(str(run_dir))
    per_task, saved_metrics = {}, {}
    for task in task_names:
        try:
            name, targets, preds = pu.load_task_predictions_from_h5(h5_path, task)
        except (KeyError, ValueError) as err:
            if verbose:
                print(f"      skipping {task}: {err}")
            continue
        per_task[name] = _per_task_entry(np.asarray(targets), np.asarray(preds))
        try:
            saved_metrics[name] = pu.load_test_metrics_from_h5(h5_path, task)
        except (KeyError, OSError):
            pass

    if not per_task:
        raise KeyError(
            f"None of the tasks {task_names} have stored predictions in {h5_path}. "
            f"Available: {pu.list_h5_prediction_tasks(h5_path)}"
        )

    with h5py.File(h5_path, "r") as f:
        loss = float(f["metrics/test_loss"][()]) if "metrics/test_loss" in f else None

    return {
        "per_task": per_task,
        "saved_test_metrics": saved_metrics,
        "loss": loss,
        "h5_path": h5_path,
    }


def _subsample_per_task(
    per_task: dict, n_samples: int | None, seed: int,
) -> tuple[dict, np.ndarray]:
    """Keep the same random subset of samples across all tasks."""
    n = len(next(iter(per_task.values()))["targets"])
    if n_samples is None or n_samples >= n:
        return per_task, np.arange(n)
    idx = np.sort(np.random.default_rng(seed).choice(n, size=n_samples, replace=False))
    subset = {
        task: _per_task_entry(entry["targets"][idx], entry["preds"][idx])
        for task, entry in per_task.items()
    }
    return subset, idx


_DEFAULT_PLOT_KWARGS = {
    "figsize_per_subplot": (2.8, 2.8),
    "suptitle_fontsize": 12,
    "title_fontsize": 8,
}


def evaluate_checkpoint(
    run_dir: str | Path,
    dataset_path: str | None = None,
    *,
    tasks: list[str] | None = None,
    n_samples: int | None = None,
    seed: int = 42,
    batch_size: int = 16,
    device: str | torch.device | None = None,
    num_workers: int = 0,
    plot: bool = True,
    rescale: bool = False,
    save_dir: str | None = None,
    plot_kwargs: dict | None = None,
    verbose: bool = True,
    img_cut_mask: bool | dict | None = None,
) -> dict:
    """
    Evaluate a trained QDST run: metrics + per-element scatter plots.

    Single entry point for both prediction sources:

    * ``dataset_path=None`` — reuse the test-split predictions saved during
      training in ``results_and_history.h5``. No weights and no forward pass,
      so this also works for a run directory or a direct path to the h5 file.
    * ``dataset_path="datasets/test/..."`` — load the checkpoint and run a
      forward pass over that dataset, i.e. evaluate on data the run never saw.
      Images are occluded with the run's training ``img_cut_mask`` unless
      ``img_cut_mask`` is passed to override or disable it.

    Both paths produce the same ``per_task`` predictions and then share the same
    metrics, rescaling and plotting, so numbers are comparable across sources.

    Predictions are in scaled target space when the run was trained with
    scaling. With ``rescale=True``, targets and predictions are mapped back to
    physical units before metrics and plots are computed (robust scaling
    reverse, plus ``expm1`` for ``tc_meV``), so MSE/MAE are in squared/absolute
    physical units. R² is scale invariant and therefore unchanged. The flag is
    a no-op for runs trained without scaling. ``loss`` is always reported in
    scaled space.

    This is a multi-task model: one forward pass predicts several targets at once
    (e.g. E_c, alpha, tc_meV). Each target is a vector of matrix elements, so
    ``plot=True`` draws one figure per task, with one subplot per element.
    Printed ``metrics[task]`` are overall (all elements together); subplot titles
    show per-element scores, which naturally differ. Use ``plot_kwargs`` to pass
    styling through to ``pu.plot_prediction_vs_true_matrix_elements``.

    Args:
        run_dir: Run directory, or a direct ``results_and_history.h5`` path when
            ``dataset_path`` is None.
        dataset_path: Dataset to run a forward pass on, or None for the stored
            test split.
        tasks: Subset of tasks to evaluate (default: all tasks of the run).
        n_samples: Random subsample size, applied to either source.
        rescale: Report metrics/plots in the original target range.
        img_cut_mask: Occlusion applied to images before the forward pass.
            Only used when ``dataset_path`` is set; stored test-split
            predictions cannot be remasked. ``None`` (default) reuses the
            run's training mask. ``False`` evaluates on full images. ``True``
            uses the default stripes mask. A dict uses the same keys as
            ``train.img_cut_mask`` (``type="stripes"|"points"|"black"``, ``Nx``,
            ``Ny``, ``dx``, ``dy``, ``reduce_factor`` / ``nth_points``,
            ``offset``; black needs no extra keys).
    """
    from_dataset = dataset_path is not None
    n_steps = 4 if from_dataset else 3
    step = 0

    def log(msg: str) -> None:
        nonlocal step
        step += 1
        if verbose:
            print(f"[{step}/{n_steps}] {msg}")

    log(f"Load run: {run_dir}")
    meta = load_run_metadata(run_dir, require_weights=from_dataset)
    n_dots = meta["n_dots"]
    task_names = list(tasks) if tasks else meta["task_names"]
    if verbose:
        print(f"      tasks={task_names}, n_dots={n_dots}, use_scaling={meta['use_scaling']}")

    saved_test_metrics = {}
    sample_idx = None
    context_vector_size = None
    img_cut_mask_cfg = None

    if from_dataset:
        if device is not None and not isinstance(device, torch.device):
            device = torch.device(device)
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        log(f"Load dataset inputs/targets: {dataset_path}")
        # Build loader first so context_vector_size matches create_context().
        # Default: reuse the run's img_size / img_cut_mask so eval matches training.
        train_cfg = meta["confs"].get("train")
        if img_cut_mask is None:
            img_cut_mask_cfg = u.resolve_img_cut_mask_cfg(train_cfg)
        else:
            img_cut_mask_cfg = u.resolve_img_cut_mask_cfg({"img_cut_mask": img_cut_mask})
        img_size = u.resolve_img_size_cfg(train_cfg)
        no_offset = u.resolve_no_offset_cfg(meta["confs"].get("model"))
        size_inv = u.resolve_size_inv_cfg(meta["confs"].get("model"))
        use_geometry_pe = u.resolve_use_geometry_pe(meta["confs"].get("model"))
        # Match training: blind_test keeps only the first 2 cuts.
        num_cuts = 2 if meta["confs"].get("model", {}).get("blind_test", False) else None
        loader, sample_idx, context_vector_size = build_eval_loader(
            dataset_path,
            task_names,
            n_dots,
            meta["stats_dict"],
            meta["use_scaling"],
            n_samples=n_samples,
            seed=seed,
            batch_size=batch_size,
            device=device,
            num_workers=num_workers,
            img_cut_mask_cfg=img_cut_mask_cfg,
            img_size=img_size,
            no_offset=no_offset,
            size_inv=size_inv,
            num_cuts=num_cuts,
            use_geometry_pe=use_geometry_pe,
        )
        if verbose:
            if img_size is not None:
                print(f"      img_size={list(img_size)}")
            print(f"      no_offset={no_offset}")
            print(f"      size_inv={size_inv}")
            print(f"      use_geometry_pe={use_geometry_pe}")
            if num_cuts is not None:
                print(f"      blind_test: num_cuts={num_cuts}")
            if img_cut_mask_cfg is not None:
                source = "override" if img_cut_mask is not None else "training"
                print(
                    f"      img_cut_mask={u.format_img_cut_mask_cfg(img_cut_mask_cfg)}"
                    f" ({source})"
                )
            else:
                print("      img_cut_mask=OFF (full images)")
            print(f"      n_samples={len(sample_idx)}, context_dim={context_vector_size}")

        log("Forward pass → predictions")
        # Attempt to load model with context_vector_size provided. If this fails (e.g. legacy model trained without context vector),
        # retry with context_vector_size=None or 0 as fallback.
        try:
            packed = load_model_from_run(
                run_dir,
                context_vector_size=context_vector_size,
                device=device,
                meta=meta,
            )
        except Exception as e:
            print(f"Error due to context vector size (will attempt legacy load): {e}")
            # Try None, then 0 as fallbacks for the context vector size
            try:
                packed = load_model_from_run(
                    run_dir,
                    context_vector_size=None,
                    device=device,
                    meta=meta,
                )
            except Exception as e2:
                print(f"Retry with context_vector_size=None also failed: {e2}")
                packed = load_model_from_run(
                    run_dir,
                    context_vector_size=0,
                    device=device,
                    meta=meta,
                )

        loss, per_task, _, _ = mu.evaluate_model(
            packed["model"], loader, packed["tasks_cfg"], task_names,
            n_dots=n_dots, device=device,
        )
    else:
        log("Load stored test-split predictions from results_and_history.h5")
        if img_cut_mask is not None and verbose:
            print("      img_cut_mask ignored: stored test-split predictions cannot be remasked")
        if not pu.list_h5_prediction_tasks(meta["h5_path"]):
            # Single-task run: predictions are stored without a task suffix, so
            # the run's own task name is the only label that can be trusted.
            task_names = meta["task_names"][:1]
            if verbose:
                print(f"      single-task run, evaluating {task_names}")
        stored = load_stored_test_predictions(meta["h5_path"], task_names, verbose=verbose)
        per_task = stored["per_task"]
        saved_test_metrics = stored["saved_test_metrics"]
        loss = stored["loss"]
        per_task, sample_idx = _subsample_per_task(per_task, n_samples, seed)
        task_names = list(per_task)
        if verbose:
            print(f"      n_samples={len(sample_idx)}, tasks={task_names}")

    rescaled = False
    if rescale:
        if not meta["use_scaling"]:
            if verbose:
                print("      rescale=True ignored: run was trained without scaling")
        elif meta["stats_dict"] is None:
            raise ValueError(
                "rescale=True but this run has no saved scaling stats "
                "(train_params.stats_dict in results.json)"
            )
        else:
            per_task = _rescale_per_task(per_task, meta["stats_dict"], task_names)
            rescaled = True

    metrics = {}
    space = "original target range" if rescaled else "scaled target space"
    log(f"Metrics in {space} (overall per task; subplot titles are per-element)")
    for name in task_names:
        y_true = per_task[name]["targets"]
        y_pred = per_task[name]["preds"]
        m = mu.regression_metrics(y_true, y_pred)
        metrics[name] = {
            "mse": float(m["MSE"]),
            "mae": float(m["MAE"]),
            "r2": float(m["R2"]),
            "r2_per_element": r2_score(y_true, y_pred, multioutput="raw_values"),
            "mse_per_element": mu.compute_per_element_mse(y_true, y_pred),
        }
        if verbose:
            print(
                f"      {name:8s}  output_dim={y_true.shape[1]:2d}  "
                f"MSE={metrics[name]['mse']:.6f}  "
                f"MAE={metrics[name]['mae']:.6f}  R2={metrics[name]['r2']:.4f}"
            )

    if plot:
        source_label = Path(dataset_path).name if from_dataset else "test split"
        if verbose:
            print(
                f"Plotting {len(task_names)} figures (one per task), one subplot per "
                f"matrix element.\n"
                f"  For n_dots={n_dots}: E_c has 6 elements, alpha has 9, tc_meV has 3.\n"
                f"  A 3x3 'alpha' figure is 9 subplots of the SAME predictions, "
                f"split by matrix entry — that is why their R²/MSE differ."
            )
        kwargs = {**_DEFAULT_PLOT_KWARGS, **(plot_kwargs or {})}
        for task in task_names:
            pu.plot_prediction_vs_true_matrix_elements(
                targets=per_task[task]["targets"],
                outputs=per_task[task]["preds"],
                save_dir=save_dir,
                task_name=f"{task} ({Path(meta['run_dir']).name} — {source_label})",
                plotname=f"prediction_vs_true_{task}",
                **kwargs,
            )

    return {
        "loss": None if loss is None else float(loss),
        "metrics": metrics,
        "saved_test_metrics": saved_test_metrics,
        "per_task": per_task,
        "rescaled": rescaled,
        "source": "dataset" if from_dataset else "test_split_h5",
        "task_names": task_names,
        "n_dots": n_dots,
        "sample_idx": sample_idx,
        "context_vector_size": context_vector_size,
        "run_dir": str(meta["run_dir"]),
        "dataset_path": dataset_path,
        "img_cut_mask": img_cut_mask_cfg,
    }


# ======================================================================================
# Cross-system / multi-seed comparison (radar + per-element RMSE/MAE)
#
# Builds on load_stored_test_predictions / load_run_metadata above, plus
# mu.compute_per_element_mse, mu._output_element_positions, and the drawing helpers
# in plots_utils (radar_group_r2, dotplot_element_errors).
# ======================================================================================

_TASK_ORDER = ("E_c", "alpha", "tc_meV")
_CLASS_ORDER = ("diag", "offdiag", "nn", "nnn")
_TASK_BASE = {"E_c": "E", "alpha": r"\alpha", "tc_meV": "t"}
# Off-diagonals of E_c / alpha stay pooled; tc is split by distance by default.
DEFAULT_GROUP_SPLIT = {"E_c": "none", "alpha": "none", "tc_meV": "distance"}
# Below this target std (robust-scaled units) R^2 is not interpretable.
LOW_VARIANCE_STD = 0.15

DUMMY_POSITIONS = {
    "L": np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),  # far pair (1, 2)
    "I": np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]]),  # far pair (0, 1)
}


def neighbour_mask_from_positions(positions, rtol: float = 1e-6) -> np.ndarray:
    """(n, n) bool mask of pairs at the minimum inter-dot separation.

    Distance-based, so unlike ``pu._are_grid_neighbors`` this works for 3-dot L
    and inline layouts (n_dots not a perfect square).
    """
    pos = np.asarray(positions, dtype=float)
    n = len(pos)
    if n < 2:
        raise ValueError("Need at least 2 dots to define neighbours.")
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    d_min = dist[~np.eye(n, dtype=bool)].min()
    return (np.abs(dist - d_min) <= rtol * max(d_min, 1.0)) & ~np.eye(n, dtype=bool)


def dot_positions_from_config(config_path: str | Path) -> np.ndarray:
    """Dot coordinates (n_dots, 2) from a data-generation config; sensors dropped."""
    with open(config_path) as fh:
        cfg = json.load(fh)
    n_dots = int(cfg["system"]["Ndots"])
    pos = np.asarray(cfg["geometry"]["base_geometry_positions"], dtype=float)
    return pos[:n_dots]


def _element_coords(task: str, n_dots: int) -> list[tuple[int, int]]:
    """Flat output index → (i, j), matching create_outputs / matrix_to_flat."""
    _, _, elements, _ = mu._output_element_positions(
        output_dim=_task_output_dim(task, n_dots), task=task, n_dots=n_dots,
    )
    return [(int(i), int(j)) for i, j, _ in elements]


def _task_output_dim(task: str, n_dots: int) -> int:
    if task == "tc_meV":
        return n_dots * (n_dots - 1) // 2
    if task == "E_c":
        return n_dots * (n_dots + 1) // 2
    return n_dots * n_dots


def _group_label(task: str, cls: str) -> str:
    base = _TASK_BASE[task]
    if cls == "diag":
        return rf"${base}_{{ii}}$"
    if cls == "offdiag":
        return rf"${base}_{{i \neq j}}$"
    return rf"${base}^{{\mathrm{{{cls}}}}}_{{ij}}$"


def element_groups(
    task: str, n_dots: int, positions, split: str = "none",
) -> dict[tuple[str, str], list[int]]:
    """(task, class) → flat output indices for one task."""
    coords = _element_coords(task, n_dots)
    nn = neighbour_mask_from_positions(positions)
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, (i, j) in enumerate(coords):
        if i == j:
            cls = "diag"
        elif split == "distance":
            cls = "nn" if nn[i, j] else "nnn"
        else:
            cls = "offdiag"
        groups.setdefault((task, cls), []).append(idx)
    return groups


def _per_element_metrics(targets: np.ndarray, preds: np.ndarray):
    """Per-element RMSE, MAE, R^2 and target std for one seed.

    Uses ``mu.compute_per_element_mse`` for the squared error; R^2 matches
    sklearn ``multioutput='raw_values'``.
    """
    targets = np.asarray(targets, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64)
    mse = mu.compute_per_element_mse(targets, preds)
    mae = np.mean(np.abs(preds - targets), axis=0)
    var = np.mean((targets - targets.mean(axis=0)) ** 2, axis=0)
    r2 = 1.0 - mse / np.where(var == 0, np.nan, var)
    return np.sqrt(mse), mae, r2, np.sqrt(var)


def _spread(values) -> dict:
    """mean / min / max over seeds. With 2–3 seeds a range beats a standard error."""
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.nanmean(arr)),
        "min": float(np.nanmin(arr)),
        "max": float(np.nanmax(arr)),
        "seeds": arr,
    }


def test_source_ids(run_dir: str | Path, n_sources: int) -> np.ndarray:
    """Which pooled source each test-split prediction row came from.

    Exact rather than inferred, via two pipeline facts:

    * ``build_mixed_dataset`` round-robin interleaves sources, so a sample's
      source is its global index modulo ``n_sources``;
    * ``divide_dataset`` takes the test split with
      ``train_test_split(arange(N), test_size, random_state)`` and the test
      DataLoader has ``shuffle=False``, so prediction rows follow
      ``test_indices`` in order.

    Inferring the source from targets fails here: geometry jitter and tunnel-
    coupling noise make the far pair often not the smallest, landing per-sample
    accuracy near chance.
    """
    from sklearn.model_selection import train_test_split

    meta = load_run_metadata(run_dir, require_weights=False)
    results = meta["results"]
    train_params = results.get("train_params") or {}
    confs = meta["confs"]
    n_samples = int(results.get("dataset_size") or confs.get("train", {}).get("dataset_size", 0))
    if n_samples <= 0:
        # Fall back to prediction row count * 1/test_split when dataset_size missing.
        raise ValueError(f"Cannot recover dataset_size for {run_dir}")
    test_split = train_params.get("test_split", confs.get("train", {}).get("test_split", 0.1))
    random_state = train_params.get(
        "random_state", confs.get("train", {}).get("random_state", 42),
    )
    test_indices = train_test_split(
        np.arange(n_samples), test_size=test_split, random_state=random_state,
    )[1]
    return test_indices % int(n_sources)


def _as_positions(positions) -> np.ndarray:
    if isinstance(positions, (str, Path)):
        positions = dot_positions_from_config(positions)
    return np.asarray(positions, dtype=float)


def load_multiseed_systems(
    system_runs: dict,
    tasks: tuple[str, ...] | list[str] = _TASK_ORDER,
    *,
    verbose: bool = True,
) -> dict:
    """Load stored test predictions for several systems × seeds.

    Reuses ``load_stored_test_predictions`` (reads only ``targets_*`` /
    ``outputs_*``, never ``inputs``).

    Args:
        system_runs: ``{label: {
            'runs': {seed: run_dir},
            'positions': array|config_path,   # single-geometry systems
            'geometries': {src: array|config_path},  # pooled-geometry: auto-split
        }}``. For pooled runs, ``geometries`` keys must match
        ``paths.dataset_path`` order in the model config.

    Returns:
        Raw dict for ``summarize_multiseed_systems`` (pooled systems already split).
    """
    raw, pending_splits = {}, []
    for label, spec in system_runs.items():
        geometries = spec.get("geometries")
        if geometries:
            geometries = {k: _as_positions(v) for k, v in geometries.items()}
            source_labels = list(geometries)
            positions = _as_positions(spec.get("positions", next(iter(geometries.values()))))
            pending_splits.append((label, geometries))
        else:
            source_labels = spec.get("sources")
            if "positions" not in spec:
                raise KeyError(f"{label!r}: need 'positions' or 'geometries'.")
            positions = _as_positions(spec["positions"])

        seeds, sources, n_dots = {}, {}, None
        for seed, run_dir in spec["runs"].items():
            meta = load_run_metadata(run_dir, require_weights=False)
            task_names = [t for t in tasks if t in meta["task_names"]] or list(tasks)
            stored = load_stored_test_predictions(
                meta["run_dir"], task_names, verbose=False,
            )
            per_task = {
                t: {
                    "targets": stored["per_task"][t]["targets"],
                    "outputs": stored["per_task"][t]["preds"],
                }
                for t in stored["per_task"]
            }
            n_dots = int(meta["n_dots"] or u.infer_n_dots(
                next(iter(per_task.values()))["targets"].shape[1],
                next(iter(per_task)),
            ))
            seeds[int(seed)] = per_task

            if source_labels:
                ids = test_source_ids(meta["run_dir"], len(source_labels))
                n_rows = len(next(iter(per_task.values()))["targets"])
                if len(ids) != n_rows:
                    raise ValueError(
                        f"{label} seed {seed}: recomputed test split has {len(ids)} "
                        f"rows but predictions have {n_rows}."
                    )
                sources[int(seed)] = np.array([source_labels[i] for i in ids])

        raw[label] = {
            "n_dots": n_dots,
            "positions": positions[:n_dots],
            "seeds": seeds,
        }
        if sources:
            raw[label]["sources"] = sources

    for label, geometries in pending_splits:
        raw = split_mixed_geometry(raw, label, geometries, verbose=verbose)
    return raw


def split_mixed_geometry(
    raw: dict,
    system: str,
    geometries: dict,
    *,
    verbose: bool = True,
) -> dict:
    """Split a pooled-geometry system into one entry per source geometry.

    A model trained on pooled geometries (e.g. ``qdst_mixed_geo.json``) has a
    test set where the same flat element index means different physics per
    sample: the non-nearest-neighbour pair is (1, 2) for L but (0, 1) for
    inline. Binning by one convention mixes them, and pooling also inflates
    R^2 because the between-geometry spread lands in the variance denominator.

    Requires per-sample source labels in ``raw[system]['sources']``, filled by
    ``load_multiseed_systems`` when the spec lists ``sources``.
    """
    entry = raw[system]
    if "sources" not in entry:
        raise KeyError(
            f"{system!r} has no per-sample source labels. Pass 'sources' in the "
            "load_multiseed_systems() spec, listing labels in the same order as "
            "paths.dataset_path in the model config."
        )
    n_dots = int(entry["n_dots"])
    out = {k: v for k, v in raw.items() if k != system}

    for label, pos in geometries.items():
        seeds = {}
        for seed, per_task in entry["seeds"].items():
            sel = entry["sources"][seed] == label
            if not sel.any():
                continue
            seeds[seed] = {
                t: {"targets": d["targets"][sel], "outputs": d["outputs"][sel]}
                for t, d in per_task.items()
            }
            if verbose:
                print(
                    f"{system} ({label}) seed {seed}: "
                    f"{int(sel.sum())} of {len(sel)} test rows"
                )
        if seeds:
            out[f"{system} ({label})"] = {
                "n_dots": n_dots,
                "positions": np.asarray(pos, dtype=float)[:n_dots],
                "seeds": seeds,
            }
    return out


def summarize_multiseed_systems(
    raw: dict,
    tasks: tuple[str, ...] | list[str] = _TASK_ORDER,
    group_split: dict | None = None,
) -> dict:
    """Reduce per-seed predictions to group R^2 and per-element RMSE/MAE.

    Metrics are computed per seed and only then averaged — predictions are never
    pooled across seeds, because each seed has a different train/test split.
    """
    group_split = {**DEFAULT_GROUP_SPLIT, **(group_split or {})}
    out_systems = {}
    group_keys, group_labels = [], {}

    for label, entry in raw.items():
        n_dots = int(entry["n_dots"])
        positions = np.asarray(entry["positions"], dtype=float)
        seeds = sorted(entry["seeds"])

        groups_idx = {}
        for task in tasks:
            if task not in next(iter(entry["seeds"].values())):
                continue
            groups_idx.update(
                element_groups(task, n_dots, positions, split=group_split.get(task, "none"))
            )

        per_seed = {}
        for seed in seeds:
            per_seed[seed] = {}
            for task in tasks:
                if task not in entry["seeds"][seed]:
                    continue
                pred = entry["seeds"][seed][task]
                rmse, mae, r2, tstd = _per_element_metrics(pred["targets"], pred["outputs"])
                per_seed[seed][task] = {
                    "rmse": rmse, "mae": mae, "r2": r2, "target_std": tstd,
                }

        groups = {}
        for (task, cls), idx in groups_idx.items():
            key = (task, cls)
            if key not in group_labels:
                group_keys.append(key)
                group_labels[key] = _group_label(task, cls)
            vals = [
                float(np.nanmean(per_seed[s][task]["r2"][idx]))
                for s in seeds if task in per_seed[s]
            ]
            tstd = float(np.nanmean([
                np.nanmean(per_seed[s][task]["target_std"][idx])
                for s in seeds if task in per_seed[s]
            ]))
            groups[key] = {**_spread(vals), "n_elements": len(idx), "target_std": tstd}

        elements = {}
        for task in tasks:
            if task not in per_seed[seeds[0]]:
                continue
            coords = _element_coords(task, n_dots)
            nn = neighbour_mask_from_positions(positions)
            for idx, (i, j) in enumerate(coords):
                cls = "diag" if i == j else ("nn" if nn[i, j] else "nnn")
                elements[(task, i, j)] = {
                    "cls": cls,
                    "r2": _spread([per_seed[s][task]["r2"][idx] for s in seeds]),
                    "rmse": _spread([per_seed[s][task]["rmse"][idx] for s in seeds]),
                    "mae": _spread([per_seed[s][task]["mae"][idx] for s in seeds]),
                    "target_std": _spread(
                        [per_seed[s][task]["target_std"][idx] for s in seeds]
                    ),
                }

        out_systems[label] = {
            "n_dots": n_dots,
            "positions": positions,
            "seeds": seeds,
            "groups": groups,
            "elements": elements,
        }

    present_tasks = [t for t in tasks if any(
        k[0] == t for s in out_systems.values() for k in s["groups"]
    )]
    group_keys.sort(key=lambda k: (present_tasks.index(k[0]), _CLASS_ORDER.index(k[1])))

    for label, sysres in out_systems.items():
        for key, g in sysres["groups"].items():
            if g["target_std"] < LOW_VARIANCE_STD:
                print(
                    f"[low variance] {label} {key}: target std {g['target_std']:.3f} < "
                    f"{LOW_VARIANCE_STD} scaled units, so R^2 = {g['mean']:.3f} is not "
                    "interpretable. Read RMSE/MAE for this group instead."
                )

    return {
        "tasks": tuple(present_tasks),
        "group_keys": group_keys,
        "group_labels": group_labels,
        "systems": out_systems,
    }


def make_dummy_multiseed_systems(
    seeds=(5, 13, 42),
    n_test: int = 4000,
    rng_seed: int = 0,
    seed_jitter: float = 0.012,
) -> dict:
    """Synthetic raw dict with the same structure as real runs, for layout checks.

    ``3IL-N0`` is a genuinely pooled test set (half L, half inline), so
    ``split_mixed_geometry`` can be demonstrated on it.
    """
    rng = np.random.default_rng(rng_seed)
    n_dots = 3
    spec = {
        "3L-N0": {
            "geometries": {"L": 1.0},
            "r2": {
                "E_c": {"diag": 0.990, "offdiag": 0.972},
                "alpha": {"diag": 0.986, "offdiag": 0.974},
                "tc_meV": {"nn": 0.948, "nnn": 0.872},
            },
            "tail_df": {"E_c": 4.0, "alpha": np.inf, "tc_meV": 6.0},
        },
        "3L-N1": {
            "geometries": {"L": 1.0},
            "r2": {
                "E_c": {"diag": 0.848, "offdiag": 0.792},
                "alpha": {"diag": 0.872, "offdiag": 0.826},
                "tc_meV": {"nn": 0.638, "nnn": 0.482},
            },
            "tail_df": {"E_c": 8.0, "alpha": np.inf, "tc_meV": 8.0},
        },
        "3IL-N0": {
            "geometries": {"L": 0.5, "I": 0.5},
            "r2": {
                "E_c": {"diag": 0.968, "offdiag": 0.938},
                "alpha": {"diag": 0.974, "offdiag": 0.952},
                "tc_meV": {"nn": 0.918, "nnn": 0.796},
            },
            "tail_df": {"E_c": 2.6, "alpha": np.inf, "tc_meV": 5.0},
        },
    }

    def _targets(task, positions, n):
        coords = _element_coords(task, n_dots)
        nn = neighbour_mask_from_positions(positions)
        out = np.empty((n, len(coords)))
        for k, (i, j) in enumerate(coords):
            if task == "tc_meV":
                loc, scale = (0.55, 0.45) if nn[i, j] else (-1.25, 0.40)
            elif i == j:
                loc, scale = 0.0, 1.0
            else:
                loc, scale = 0.0, 0.85
            out[:, k] = rng.normal(loc, scale, n)
        return out

    def _residuals(n, scale, df):
        if not np.isfinite(df):
            raw = rng.standard_normal(n)
        else:
            raw = rng.standard_t(df, n) / np.sqrt(df / (df - 2.0))
        return scale * raw

    raw = {}
    for label, cfg in spec.items():
        main_geom = max(cfg["geometries"], key=cfg["geometries"].get)
        per_seed, per_seed_sources = {}, {}
        for seed in seeds:
            chunks, source_ids = {}, []
            for geom, frac in cfg["geometries"].items():
                n = int(round(frac * n_test))
                source_ids.append(np.full(n, geom))
                pos = DUMMY_POSITIONS[geom]
                nn = neighbour_mask_from_positions(pos)
                for task, r2_by_cls in cfg["r2"].items():
                    targets = _targets(task, pos, n)
                    outputs = np.empty_like(targets)
                    for k, (i, j) in enumerate(_element_coords(task, n_dots)):
                        cls = "diag" if i == j else ("nn" if nn[i, j] else "nnn")
                        r2 = r2_by_cls.get(cls, r2_by_cls.get("offdiag"))
                        r2 = float(np.clip(
                            r2 * (1.0 + rng.normal(0, seed_jitter)), 0.0, 0.999,
                        ))
                        sigma = targets[:, k].std() * np.sqrt(1.0 - r2)
                        outputs[:, k] = targets[:, k] + _residuals(
                            n, sigma, cfg["tail_df"][task],
                        )
                    chunks.setdefault(task, []).append((targets, outputs))
            per_seed[seed] = {
                task: {
                    "targets": np.concatenate([c[0] for c in parts]),
                    "outputs": np.concatenate([c[1] for c in parts]),
                }
                for task, parts in chunks.items()
            }
            per_seed_sources[seed] = np.concatenate(source_ids)
        entry = {
            "n_dots": n_dots,
            "positions": DUMMY_POSITIONS[main_geom],
            "seeds": per_seed,
        }
        if len(cfg["geometries"]) > 1:
            entry["sources"] = per_seed_sources
        raw[label] = entry
    return raw


def plot_cross_system_radar(summary, **kwargs):
    """Thin wrapper around ``pu.radar_group_r2``."""
    return pu.radar_group_r2(summary, **kwargs)


def plot_cross_system_element_errors(summary, **kwargs):
    """Thin wrapper around ``pu.dotplot_element_errors``."""
    return pu.dotplot_element_errors(summary, **kwargs)


def plot_cross_system_comparison(
    system_runs: dict | None = None,
    *,
    raw: dict | None = None,
    group_split: dict | None = None,
    save_dir: str | None = None,
    radar_filename: str = "radar_group_r2.pdf",
    errors_filename: str = "element_errors.pdf",
    dummy: bool = False,
    verbose: bool = True,
    # Legacy kwargs (optional): only applied when the named system is present.
    split_system: str | None = None,
    geometries: dict | None = None,
    **radar_kwargs,
) -> dict:
    """End-to-end: load → summarise → plot.

    Pass ``system_runs``, ``raw``, or ``dummy=True``. Any entry with a
    ``geometries`` dict is auto-split; include/omit systems freely.
    Extra kwargs go to the radar (e.g. ``radial='nines'``).
    """
    if dummy:
        raw = make_dummy_multiseed_systems()
        raw = split_mixed_geometry(
            raw, "3IL-N0",
            {"L": DUMMY_POSITIONS["L"], "I": DUMMY_POSITIONS["I"]},
            verbose=verbose,
        )
    elif raw is None:
        if system_runs is None:
            raise ValueError("Pass system_runs, raw, or dummy=True.")
        raw = load_multiseed_systems(system_runs, verbose=verbose)

    if split_system is not None and split_system in raw:
        if geometries is None:
            raise ValueError("geometries is required when split_system is set.")
        raw = split_mixed_geometry(raw, split_system, geometries, verbose=verbose)

    summary = summarize_multiseed_systems(raw, group_split=group_split)
    if verbose:
        print(f"systems: {list(summary['systems'])}")
        print(f"group axes: {[summary['group_labels'][k] for k in summary['group_keys']]}")

    radar = plot_cross_system_radar(
        summary, save_dir=save_dir, filename=radar_filename, **radar_kwargs,
    )
    errors = plot_cross_system_element_errors(
        summary, save_dir=save_dir, filename=errors_filename,
    )
    return {"raw": raw, "summary": summary, "radar": radar, "errors": errors}
