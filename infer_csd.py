"""Load a trained QDST run and predict device parameters for a few CSDs.

Example:
    python infer_csd.py \
        --run external/weights/QDST-70-3L-N0-S1_seed42_2026-09-30_20-18-52 \
        --data external/70-3L-N0-S1-T__1 --n 5

The run directory must contain the .pth weights, results_and_history.h5
(model config) and results.json (target scaling stats). Each datapoint folder
holds data.npz (context + ground truth) and cut_*.png (the CSD cuts).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

import src.utilities.eval as ev
import src.utilities.model_utils as mu
import src.utilities.utils as u
from src.utilities.dataset import FolderQDSTDataset


def normalize_cut(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Per-cut robust normalisation of signal_raw (copy of _normalize_cut on multiple-sensors)."""
    p1, p50, p99 = np.percentile(x, [1.0, 50.0, 99.0])
    spread = p99 - p1
    if spread <= 1e-6 * max(np.abs([p1, p50, p99]).max(), 1e-30):
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - p50) / spread, -clip, clip).astype(np.float32)


class RawSignalDataset(FolderQDSTDataset):
    """Same as FolderQDSTDataset, but feeds data.npz["signal_raw"] instead of cut_*.png."""

    def __getitem__(self, idx: int):
        sig = np.load(self.npz_paths[int(self.split_indices[idx])])["signal_raw"][0]  # (B, H, W)
        imgs = torch.from_numpy(np.stack([normalize_cut(c) for c in sig])[:, None])  # (B, 1, H, W)
        return self._apply_cut_mask(imgs), self.context[idx], {k: v[idx] for k, v in self.outputs.items()}


flat_to_matrix = u.flat_to_matrix  # also used by src.reporting.patches.SubsystemPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="qudset_weights/70-3L-N0-S1/QDST-70-3L-N0-S1_seed42_2026-10-06_23-49-59")
    parser.add_argument("--data", default="datasets/70-3L-N0-S1-mr-test")
    parser.add_argument("--n", type=int, default=5, help="number of datapoints to infer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--plot", metavar="DIR", help="save true-vs-pred R2 plots (physical units, all datapoints) to DIR")
    parser.add_argument("--scaled", action="store_true", help="with --plot: keep targets in robust-scaled (training) space")
    parser.add_argument("--input", choices=["raw", "png"], default="raw",
                        help="model input: normalised signal_raw from data.npz (what the run was trained on) or cut_*.png (main loader)")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.input == "raw":
        ev.FolderQDSTDataset = RawSignalDataset  # build_eval_loader looks the class up in ev

    if args.plot:
        # Same forward pass over the whole dataset; rescale undoes robust scaling
        # and tc log1p (skip with --scaled).
        out = ev.evaluate_checkpoint(args.run, args.data, rescale=not args.scaled, plot=True, save_dir=args.plot, device=device)
        for task, m in out["metrics"].items():
            print(task, "R2 per element:", np.round(m["r2_per_element"], 3))
        return

    # 1. Run metadata: model config, tasks, n_dots, target scaling stats.
    meta = ev.load_run_metadata(args.run)
    tasks, n_dots = meta["task_names"], meta["n_dots"]

    # 2. CSD cuts + context for n random datapoints (targets loaded only for comparison).
    use_geometry_pe = u.resolve_use_geometry_pe(meta["confs"].get("model"))
    loader, sample_idx, context_dim = ev.build_eval_loader(
        args.data, tasks, n_dots, meta["stats_dict"], meta["use_scaling"],
        n_samples=args.n, seed=args.seed, batch_size=args.n, device=device,
        img_cut_mask_cfg=u.resolve_img_cut_mask_cfg(meta["confs"].get("train")),
        use_geometry_pe=use_geometry_pe,
    )

    # 3. Build QDST from the stored config and load the weights.
    model = ev.load_model_from_run(args.run, context_vector_size=context_dim, device=device, meta=meta)["model"]

    # 4. Forward pass. Outputs are in robust-scaled space -> map back to physical units.
    from src.utilities.dataset import unpack_qdst_batch
    imgs, context, targets, node_coords = unpack_qdst_batch(next(iter(loader)))
    with torch.no_grad():
        preds = mu.run_model_forward(
            model, imgs.to(device), context.to(device), tasks=tasks, n_dots=n_dots,
            node_coords=None if node_coords is None else node_coords.to(device),
        )

    npz_paths = u.list_datapoint_npz_paths(args.data)
    np.set_printoptions(precision=3, suppress=True)
    for task in tasks:
        stats = ev._task_target_stats(meta["stats_dict"], task)
        p = preds[task].cpu().numpy()
        t = targets[task].cpu().numpy()
        if meta["use_scaling"]:
            p, t = u.robust_scaling_reverse(p, stats), u.robust_scaling_reverse(t, stats)
        if task == "tc_meV":
            p, t = np.expm1(p), np.expm1(t)
        print(f"\n=== {task} ===")
        for k, i in enumerate(sample_idx):
            print(f"-- {npz_paths[i]}")
            print("pred:\n", flat_to_matrix(p[k], task, n_dots))
            print("true:\n", flat_to_matrix(t[k], task, n_dots))


if __name__ == "__main__":
    main()
