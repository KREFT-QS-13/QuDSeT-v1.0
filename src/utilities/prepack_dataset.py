#!/usr/bin/env python3
"""Pack datapoint folders into one cached.h5 (metadata + signal_raw).

Uniform resolutions → format 3 (contiguous ``/signal_raw``).
Mixed resolutions → format 4 (``signal_raw`` under each ``datapoint_i``).
"""
import argparse
import os
import sys

import h5py

_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_script_dir))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
import src.utilities.utils as u


def main():
    parser = argparse.ArgumentParser(description="Pack a dataset into cached.h5.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-p", "--dataset-path", type=str)
    group.add_argument("-c", "--config", type=str)
    parser.add_argument("-o", "--output", type=str, default=None)
    parser.add_argument("-n", "--num-workers", type=int, default=16)
    args = parser.parse_args()

    if args.config:
        import json
        with open(args.config, "r") as f:
            dataset_path = json.load(f)["paths"]["dataset_path"]
    else:
        dataset_path = args.dataset_path

    dataset_path = dataset_path.rstrip(os.sep)
    if not os.path.isdir(dataset_path):
        print(f"Error: not a directory: {dataset_path}")
        sys.exit(1)

    output_path = args.output or u.get_dataset_cache_path(dataset_path + "/")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    npz_paths = u.list_datapoint_npz_paths(dataset_path)
    print(f"Loading metadata from {dataset_path} ({len(npz_paths)} datapoints)...")
    data, _, missing_folders, failed_folders = u.load_all_data(
        dataset_path, load_images=False, num_workers=args.num_workers,
    )
    print(f"Writing {output_path} ...")
    u.write_dataset_cache_h5(output_path, data, npz_paths)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    with h5py.File(output_path, "r") as f:
        fmt = u.cache_format_version(f)
        if fmt >= 4:
            layout = "per-datapoint signal_raw (mixed resolutions)"
        else:
            layout = f"contiguous /signal_raw {tuple(f[u.SIGNAL_NPZ_KEY].shape)}"
    print(f"Done ({size_mb:.1f} MB), format_version={fmt}, {layout}.")
    if missing_folders or failed_folders:
        print(f"Warnings: missing={len(missing_folders)}, failed={len(failed_folders)}")


if __name__ == "__main__":
    main()
