import argparse
import json
import os, time
import glob
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import src.utilities.utils as u


def count_umber_of_folders(path: str, prefix: str) -> int:
    return len([f for f in os.listdir(path) if f.startswith(prefix)])


def _generate_datapoint_worker(args):
    """Worker for parallel generation. Must be a top-level function for pickling."""
    config, datapoint_id, output_dir, id_offset = args
    np.random.seed(id_offset + datapoint_id)
    success = u.generate_datapoint(config, datapoint_id, output_dir)
    return datapoint_id, success


def _run_sequential_generation(config, output_dir, num_realizations, id_offset):
    successful_count = 0
    failed_count = 0
    for i in range(num_realizations):
        print(f"Generating realization {i + 1}/{num_realizations}...")
        np.random.seed(id_offset + i)
        success = u.generate_datapoint(config, successful_count, output_dir)
        if success:
            successful_count += 1
        else:
            failed_count += 1
            print("Failed to generate datapoint. Retrying with next index...")
    return successful_count, failed_count


def _run_parallel_generation(config, output_dir, num_realizations, num_workers, id_offset):
    """
    Generate datapoints in parallel, one fixed id per realization (0 .. N-1).
    Datapoint ``i`` is seeded with ``id_offset + i``; runs whose seed ranges
    overlap produce identical datapoints.
    Failed ids are retried until all succeed or the attempt budget is exhausted.
    """
    pending_ids = set(range(num_realizations))
    successful_count = 0
    failed_count = 0
    round_idx = 0

    print(f"Parallel generation with {num_workers} workers ({num_realizations} datapoint ids)...")

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        while pending_ids and round_idx < num_realizations:
            round_idx += 1
            batch = sorted(pending_ids)
            print(
                f"Round {round_idx}: generating {len(batch)} datapoint(s) "
                f"({successful_count}/{num_realizations} done)..."
            )
            tasks = [(config, datapoint_id, output_dir, id_offset) for datapoint_id in batch]
            results = list(executor.map(_generate_datapoint_worker, tasks))

            still_pending = set()
            for datapoint_id, success in results:
                if success:
                    pending_ids.discard(datapoint_id)
                    successful_count += 1
                else:
                    failed_count += 1
                    still_pending.add(datapoint_id)
                    print(f"Failed datapoint {datapoint_id:05d}, will retry.")
            pending_ids = still_pending

    if pending_ids:
        print(
            f"Warning: {len(pending_ids)} datapoint(s) failed after "
            f"{num_realizations} attempt rounds: {sorted(pending_ids)}"
        )

    return successful_count, failed_count


def process_single_config(
    config_path: str,
    num_samples: int = 5,
    use_sensor_signal_override: bool = None,
    num_workers: int = 1,
    simulate_override: bool = None,
    id_offset: int = 0,
):
    """
    Process a single config file and generate the specified number of samples.
    
    Parameters
    ----------
    config_path : str
        Path to the configuration JSON file
    num_samples : int
        Number of samples to generate for this config (default: 5)
    """
    print(f"\n{'='*80}")
    print(f"Processing config: {config_path}")
    print(f"{'='*80}")
    
    config = json.load(open(config_path))

    Ndots = config["system"]["Ndots"] # number of 'working' quantum dots
    Nsensors = config["system"]["Nsensors"] # number of sensors
    Ngates = config["system"]["Ngates"] # number of gates
    assert Ndots + Nsensors == Ngates, "The number of dots plus the number of sensors must be equal to the number of gates."

    ks = config["CSD_generation"].get("ks", None)
    
    simulate = config["CSD_generation"].get("simulate", True)
    if simulate_override is not None:
        simulate = simulate_override
        config["CSD_generation"]["simulate"] = simulate
    csd_cfg = config["CSD_generation"]
    # Canonical key is use_sensor_signal; accept legacy use_sensor as alias.
    use_sensor_signal = csd_cfg.get("use_sensor_signal", csd_cfg.get("use_sensor", True))
    if isinstance(use_sensor_signal, str):
        use_sensor_signal = use_sensor_signal.strip().lower() in ("1", "true", "yes")
    if use_sensor_signal_override is not None:
        use_sensor_signal = use_sensor_signal_override
    config["CSD_generation"]["use_sensor_signal"] = use_sensor_signal
    config["CSD_generation"].pop("use_sensor", None)
    save_png_images = bool(config["CSD_generation"].get("save_png_images", False))
    config["CSD_generation"]["save_png_images"] = save_png_images
    system_name = config["CSD_generation"].get("system_name", f'N-{Ndots}_S-{Nsensors}')
    path_to_end_folder = config["CSD_generation"].get("path_to_end_folder", "datasets/")
    folder_name =  f'{system_name}__{count_umber_of_folders(path_to_end_folder, system_name)+1}'
    
    Number_of_realizations = config["CSD_generation"]["number_of_realizations"]
    if num_samples is not None:
        Number_of_realizations = num_samples

    # Create the main system folder at the start
    system_folder_path = os.path.join(path_to_end_folder, folder_name)
    os.makedirs(system_folder_path, exist_ok=True)
    print(f"Created system folder: {system_folder_path}")
    with open(os.path.join(system_folder_path, "generation_info.json"), "w") as f:
        json.dump(
            {
                "config_path": config_path,
                "id_offset": int(id_offset),
                "num_realizations": int(Number_of_realizations),
                "num_workers": int(num_workers),
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            f,
            indent=2,
        )

    res_cfg = config["system"]["resolution"]
    if isinstance(res_cfg, (list, tuple)):
        res_desc = f"log-uniform in [{res_cfg[0]}, {res_cfg[1]}] px (per datapoint)"
    else:
        res_desc = f"fixed {res_cfg} px"

    print("Dataset generation configuration:")  
    print(f"K: {Ndots + Nsensors}, N: {Ndots}, S: {Nsensors}")
    print(f"System name: {system_name}")
    print(f"Simulate (run qdarts CSD): {simulate}")
    print(f"CSD resolution: {res_desc}")
    print(f"Signal storage: signal_raw float32 in data.npz")
    print(f"Save PNG images: {save_png_images}")
    print(f"Use sensor signal: {use_sensor_signal}")
    print(f"Path where the dataset will be saved: {path_to_end_folder}")
    print(f"System folder: {folder_name}")
    print(f"Workers: {num_workers}")
    print(f"Seed id offset: {id_offset}")
    print(f"Starting generation of {Number_of_realizations} realizations...")

    start_time = time.time()
    if num_workers <= 1:
        successful_count, failed_count = _run_sequential_generation(
            config, system_folder_path, Number_of_realizations, id_offset
        )
    else:
        successful_count, failed_count = _run_parallel_generation(
            config, system_folder_path, Number_of_realizations, num_workers, id_offset
        )
    
    end_time = time.time()
    print(f"\nGeneration complete for {config_path}!")
    print(f"Saved under the path: {system_folder_path}")
    print(f"Successfully generated: {successful_count} datapoints")
    print(f"Successful/Failed ratio: {successful_count}/{failed_count}")
    print(f"Time taken: {end_time - start_time:.2f} seconds.")
    if (successful_count + failed_count) > 0:
        print(f"Average time per datapoint: {(end_time - start_time)/(successful_count + failed_count):.2f} seconds.")
    
    return {
        'config_path': config_path,
        'system_folder_path': system_folder_path,
        'successful_count': successful_count,
        'failed_count': failed_count,
        'time_taken': end_time - start_time
    }

def main():
    parser = argparse.ArgumentParser(description="Generating a dataset.")
    parser.add_argument('-c', type=str, default=None, 
                       help='Path to a single config file. If not provided, processes all JSON files in configs/')
    parser.add_argument('--configs-dir', type=str, default='configs',
                       help='Directory containing config files (default: configs)')
    parser.add_argument('--num-samples', type=int, default=None,
                       help='Number of samples per config. If omitted, uses config["CSD_generation"]["number_of_realizations"] (default there: 5)')
    parser.add_argument('--use-sensor-signal', action=argparse.BooleanOptionalAction, default=None,
                       help='Override use_sensor_signal from config. If omitted, uses the value from the config JSON.')
    parser.add_argument('--num-workers', type=int, default=1,
                       help='Number of parallel workers for datapoint generation (default: 1 = sequential).')
    parser.add_argument('--not-simulate', dest='simulate', action='store_false', default=None,
                       help='Skip the qdarts CSD simulation entirely: only generate the physical '
                            'parameters (capacitances, alpha, Ec, tc, geometry) and save data.npz. '
                            'Fast, for ensemble characterization.')
    parser.add_argument('--id-offset', type=int, default=None,
                       help='Seed datapoint i with id_offset + i. Default: random offset (stored in '
                            'generation_info.json). Pass the same value to reproduce or pair datasets; '
                            'existing datasets made before this option used 0.')

    args = parser.parse_args()
    if args.id_offset is None:
        # np.random.seed needs < 2**32; the full range makes overlapping seed ranges negligible.
        args.id_offset = int(np.random.randint(0, 2**32 - 10**7))
        print(f"Using random id offset: {args.id_offset}")
    else:
        print(f"Using id offset: {args.id_offset}")
    # If a specific config file is provided, process only that one
    if args.c:
        results = [process_single_config(
            args.c, args.num_samples, args.use_sensor_signal, args.num_workers,
            args.simulate, args.id_offset
        )]
    else:
        # Process all JSON files in the configs directory
        config_files = glob.glob(os.path.join(args.configs_dir, '*.json'))
        config_files.sort()  # Process in alphabetical order
        
        if not config_files:
            print(f"No JSON config files found in {args.configs_dir}")
            return
        
        print(f"Found {len(config_files)} config files in {args.configs_dir}")
        print(f"Will generate {args.num_samples} samples for each config file")
        
        results = []
        overall_start_time = time.time()
        
        for config_file in config_files:
            result = process_single_config(
                config_file, args.num_samples, args.use_sensor_signal, args.num_workers,
                args.simulate, args.id_offset
            )
            results.append(result)
        
        overall_end_time = time.time()
        
        # Print summary
        print(f"\n{'='*80}")
        print("SUMMARY - All Configs Processed")
        print(f"{'='*80}")
        total_successful = sum(r['successful_count'] for r in results)
        total_failed = sum(r['failed_count'] for r in results)
        total_time = overall_end_time - overall_start_time
        
        print(f"Total configs processed: {len(results)}")
        print(f"Total successful datapoints: {total_successful}")
        print(f"Total failed datapoints: {total_failed}")
        print(f"Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        if (total_successful + total_failed) > 0:
            print(f"Average time per datapoint: {total_time/(total_successful + total_failed):.2f} seconds")
        
        print(f"\nPer-config results:")
        for r in results:
            print(f"  {os.path.basename(r['config_path'])}: {r['successful_count']} successful, {r['failed_count']} failed")

if __name__ == "__main__":
    main()
