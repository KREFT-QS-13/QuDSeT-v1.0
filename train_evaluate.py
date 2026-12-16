import argparse
import gc
import os
import random
import torch
import numpy as np
import time
import json

import src.utilities.model_utils as mu
import src.utilities.utils as u
from src.utilities.dataset import peek_image_shape

def set_seed(seed: int):
    '''Seed python, numpy and torch (CPU+CUDA) for reproducible runs.'''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def tsem(model_config_path:str, num_dps:int=None, weights_path:str=None, task:dict=None, seed:int=None):
    '''
    Train and evaluate models on the given dataset.
    Args:
        model_config_path: Path to the model configuration file.
        num_dps: Number of datapoints to use. If -1, use all datapoints.
        weights_path: Path to the weights to load for the model.
        seed: Random seed. Overrides train.random_state in the config when provided.
    '''

    # Load configuration from JSON file
    try:
        with open(model_config_path, 'r') as f:
            confs = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {model_config_path}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in configuration file {model_config_path}: {e}")
    except Exception as e:
        raise RuntimeError(f"Error loading configuration file {model_config_path}: {e}")

    if seed is not None:
        confs['train']['random_state'] = seed
        confs['model']['name'] = f"{confs['model']['name']}_seed{seed}"
    set_seed(confs['train']['random_state'])
    
    # Extract paths
    if 'paths' not in confs:
        raise KeyError("'paths' key not found in configuration file")
    dataset_paths = u.normalize_dataset_paths(confs['paths']['dataset_path'])
    main_dir_results = confs['paths']['main_dir_results']
    num_workers = confs['paths'].get('data_loader_workers', 8)
    dataloader_num_workers = confs['paths'].get('dataloader_num_workers', num_workers)
    dataloader_timeout = float(confs['paths'].get('dataloader_timeout', 120.0))
    random_state = confs['train']['random_state']

    imgs = None
    cache_path_arg = None
    npz_paths = None
    multi_source = len(dataset_paths) > 1

    if multi_source:
        # Mix folders into one interleaved dataset (equal draw per source).
        print(f"Building mixed dataset from {len(dataset_paths)} sources...")
        data, npz_paths, counts = u.build_mixed_dataset(
            dataset_paths,
            num_workers=num_workers,
            num_dps=num_dps,
            seed=random_state,
        )
        # Budget already applied inside the mixer.
        num_dps = None
        print(f"Per-source counts: {counts}")
    else:
        dataset_path = dataset_paths[0]
        cache_path = u.get_dataset_cache_path(dataset_path)
        if os.path.isfile(cache_path):
            print(f"Opening dataset cache (metadata only): {cache_path} (num_workers={num_workers})")
            opened = u.open_dataset_cache(cache_path, num_workers=num_workers)
            if opened is not None:
                data = opened
                cache_path_arg = cache_path
            else:
                print("Cache invalid or empty; loading metadata from source folders...")
                data, npz_paths, _ = u.build_mixed_dataset(
                    dataset_paths,
                    num_workers=num_workers,
                    num_dps=None,
                    seed=random_state,
                )
        else:
            print(f"Loading dataset metadata from {dataset_path}... (num_workers={num_workers})")
            data, npz_paths, _ = u.build_mixed_dataset(
                dataset_paths,
                num_workers=num_workers,
                num_dps=None,
                seed=random_state,
            )

    no_offset = u.resolve_no_offset_cfg(confs.get('model'))
    size_inv = u.resolve_size_inv_cfg(confs.get('model'))
    print(f"Context no_offset={no_offset} size_inv={size_inv} "
          f"(model.context_encoder.no_offset / size_inv)")

    tasks_cfg = mu.build_tasks_from_config(confs['model']) if task is None else task
    task_names = list(tasks_cfg.keys())
    blind_test = confs['model'].get('blind_test', False)
    divide_4il = bool(confs['model'].get('4IL_divide', False))

    n_dots = confs['model'].get('n_dots')
    if n_dots is None and data.get('geometry'):
        n_dots = int(np.asarray(data['geometry'][0]).squeeze().shape[0])
        print(f"Inferred n_dots={n_dots} from geometry (number of active dots).")

    parent_ids = None
    carve_cut_ids = None
    use_geometry_pe = u.resolve_use_geometry_pe(confs.get('model'))
    node_coords = None
    if divide_4il:
        from src.utilities.subsystems import expand_4il
        n_parents = len(data['cuts'])
        if num_dps is not None and num_dps > 0:
            if num_dps > n_parents:
                raise ValueError(
                    f"num_dps={num_dps} exceeds number of 4IL parents ({n_parents})."
                )
            data = {k: v[:num_dps] for k, v in data.items()}
            if npz_paths is not None:
                npz_paths = npz_paths[:num_dps]
            n_parents = num_dps
            print(f"4IL_divide: using {n_parents} parent datapoints from {dataset_paths}.")
        else:
            print(f"4IL_divide: using all {n_parents} parent datapoints from {dataset_paths}.")
        confs['model']['n_dots'] = 3
        n_dots = 3
        context, outputs, parent_ids, carve_cut_ids, sub_names, carved_coords = expand_4il(
            data, task_names, no_offset=no_offset, size_inv=size_inv
        )
        if use_geometry_pe:
            if carved_coords is None:
                raise ValueError(
                    "model.use_geometry_pe=true but 4IL carve produced no geometry; "
                    "ensure the dataset stores 'geometry'."
                )
            node_coords = carved_coords
        print(
            f"4IL_divide: carved {len(context)} virtual samples "
            f"({len(set(sub_names))} subsystems × {n_parents} parents)."
        )
        del data
        gc.collect()
    else:
        context = u.create_context(data, no_offset=no_offset, size_inv=size_inv)
        outputs = u.create_outputs_multi(data, task_names, n_dots=n_dots)
        if use_geometry_pe:
            node_coords = u.create_node_coords(data, n_dots)
        del data
        gc.collect()

        num_samples = len(context)
        for task_name, task_outputs in outputs.items():
            assert len(task_outputs) == num_samples, (
                f"Data alignment error: context={num_samples}, {task_name}={len(task_outputs)}"
            )

        if num_dps is not None and num_dps > 0 and num_dps <= num_samples:
            context = context[:num_dps]
            outputs = {name: tensor[:num_dps] for name, tensor in outputs.items()}
            if node_coords is not None:
                node_coords = node_coords[:num_dps]
            if npz_paths is not None:
                npz_paths = npz_paths[:num_dps]
            print(f"Data loaded. Using {num_dps} datapoints from {dataset_paths}.")
        elif num_dps is None:
            print(f"Data loaded. Using all {num_samples} datapoints from {dataset_paths}.")
        else:
            raise ValueError(
                f"Number of datapoints to use must be between 0 and {num_samples}. Got {num_dps}."
            )

    print(f"Geometry PE use_geometry_pe={use_geometry_pe}")

    if blind_test:
        print("Blind test mode: using only first 2 measurements")
        context = context[:, :2]
    num_cuts = context.shape[1]

    task_output_sizes = {name: tensor.shape[1] for name, tensor in outputs.items()}
    if n_dots is None:
        n_dots = u.infer_n_dots_from_outputs(outputs)

    input_shape = list(
        peek_image_shape(
            cache_path=cache_path_arg,
            npz_path=npz_paths[0] if npz_paths else None,
            img_size=u.resolve_img_size_cfg(confs.get("train")),
        )
    )
    input_shape[0] = num_cuts
    num_measurements = num_cuts
    
    mask_cfg = u.resolve_img_cut_mask_cfg(confs.get("train"))
    h, w = int(input_shape[-2]), int(input_shape[-1])
    if mask_cfg is None:
        print(f"Visible pixels per cut: {h * w}/{h * w} (100.0%) over {num_cuts} cuts")
    else:
        mask, pct = u.build_img_cut_mask(mask_cfg, res=[h, w])
        n_vis = int(mask.sum().item())
        print(
            f"img_cut_mask {u.format_img_cut_mask_cfg(mask_cfg)} | "
            f"visible pixels={n_vis}/{h * w} ({pct:.2f}%) per cut, "
            f"{num_cuts} cuts"
        )

    # Match ContextEncoder input dim to create_context() output (last axis).
    context_vector_size = int(context.shape[-1])
    print(f"Using context_vector_size={context_vector_size} from create_context().")

    vector_output_dims = mu.resolve_vector_output_dims(
        tasks_cfg, outputs=outputs, n_dots=n_dots,
    )
    if vector_output_dims:
        print(f"Vector task output dims: {vector_output_dims}")
        if any(u.is_vector_task(n, tasks_cfg[n]) for n in vector_output_dims) and not no_offset:
            print(
                "WARNING: v_offset (or other vector offset) task is enabled but "
                "context_encoder.no_offset=false — offset is also in the context."
            )

    model, n_dots, tasks_cfg = mu.build_qdst_from_config(
        confs,
        n_dots=n_dots,
        context_vector_size=context_vector_size,
        vector_output_dims=vector_output_dims or None,
    )

    pw = confs['train'].get('pretrained_weights')
    ckpt = weights_path or (pw.get('path') if pw else None)
    if ckpt:
        mu.load_qdst_components(
            model,
            ckpt,
            components=(pw or {}).get('components'),
            freeze=(pw or {}).get('freeze', False),
        )
        print(f"Loaded weights from {ckpt}")

    pw = confs['train'].get('pretrained_weights')
    ckpt = weights_path or (pw.get('path') if pw else None)
    if ckpt:
        mu.load_qdst_components(
            model,
            ckpt,
            components=(pw or {}).get('components'),
            freeze=(pw or {}).get('freeze', False),
        )
        print(f"Loaded weights from {ckpt}")

    print(
        f"Training model {model.name} with {num_measurements} measurements, "
        f"n_dots={n_dots}, {model.encoder.__class__.__name__} encoder, "
        f"decoder_mode={model.decoder_mode}."
    )

    # Check available devices and print type and device name
    if torch.cuda.is_available():
        num_devices = torch.cuda.device_count()
        print(f"CUDA is available. Number of GPU devices: {num_devices}")
        for i in range(num_devices):
            device_name = torch.cuda.get_device_name(i)
            print(f"GPU device {i}: {device_name}")
        print(f"Using device: cuda:0 ({torch.cuda.get_device_name(0)})")
    else:
        print(f"CUDA is not available. Using CPU.")
        print(f"Device: cpu")
    
    print(f"""Detailed model parameters: 
    - name: {model.name}
    - tasks: {', '.join(model.task_names)}
    - n_dots: {n_dots}
    - num_measurements (B): {num_measurements}
    - dropout: {confs['model']['dropout']}

    - output_sizes (flat): {task_output_sizes}
    - pe_mode: {model.pe_mode}
    - decoder_mode: {model.decoder_mode}
    - encoder_type: {model.encoder_blocks[0].__class__.__name__}
    - num_sab_layers: {len(model.encoder_blocks)}
    - num_seed_vectors: {model.pma.num_seeds}""")

    # Count parameters
    print("\nModel parameters breakdown:")
    encoder_total = sum(p.numel() for p in model.encoder.parameters())
    encoder_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    print(f"  Shared image encoder: {encoder_total:,} (Trainable: {encoder_trainable:,})")

    set_total = sum(p.numel() for p in model.encoder_blocks.parameters()) + sum(p.numel() for p in model.pma.parameters())
    set_trainable = sum(p.numel() for p in model.encoder_blocks.parameters() if p.requires_grad) + sum(p.numel() for p in model.pma.parameters() if p.requires_grad)
    print(f"  Set encoder (SAB/ISAB + PMA): {set_total:,} (Trainable: {set_trainable:,})")

    decoder_total = sum(p.numel() for p in model.decoders.parameters())
    decoder_trainable = sum(p.numel() for p in model.decoders.parameters() if p.requires_grad)
    matrix_names = getattr(model, "matrix_task_names", model.task_names)
    print(f"  Query decoder(s) [{', '.join(matrix_names)}]: {decoder_total:,} (Trainable: {decoder_trainable:,})")
    if getattr(model, "vector_heads", None):
        vh_total = sum(p.numel() for p in model.vector_heads.parameters())
        vh_train = sum(p.numel() for p in model.vector_heads.parameters() if p.requires_grad)
        print(
            f"  Vector head(s) [{', '.join(model.vector_task_names)}]: "
            f"{vh_total:,} (Trainable: {vh_train:,})"
        )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total model parameters: {total_params:,} (Trainable: {trainable_params:,})\n")
    
    batch_size = confs['train']['batch_size']
    epochs = confs['train']['epochs']
    learning_rate = confs['train']['learning_rate']
    val_split = confs['train']['val_split']
    test_split = confs['train']['test_split']
    use_scaling = confs['train']['use_scaling']
    use_lr_scheduler = confs['train']['use_lr_scheduler']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    results = mu.train_evaluate_and_save_models(
        model=model,
        imgs=imgs,
        context=context,
        outputs=outputs,
        save_dir=main_dir_results,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        val_split=val_split,
        test_split=test_split,
        random_state=random_state,
        use_scaling=use_scaling,
        use_lr_scheduler=use_lr_scheduler,
        config=confs,
        n_dots=n_dots,
        cache_path=cache_path_arg,
        npz_paths=npz_paths,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_timeout=dataloader_timeout,
        dataset_size=len(context),
        input_shape=input_shape,
        num_cuts=num_cuts,
        parent_ids=parent_ids,
        carve_cut_ids=carve_cut_ids,
        node_coords=node_coords,
    )

    print("Training, evaluation, and saving complete!")

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate models")
    parser.add_argument('-c', type=str, required=False, default='configs/model/qdst_3L_N0.json',
                        help='Path to the configuration file to the whole process of training, evaluating and saving the model. Mandatory. Format: json.')
    parser.add_argument('-n', type=int, required=False, default=None, 
                        help='Number of datapoints to use. If None, use all datapoints.')
    parser.add_argument('-pw', type=str, required=False, default=None, help="Path to weights to load for the model.")
    parser.add_argument('-t', type=dict, required=False, default=None, help="Task to train on. If None, train on all tasks.")
    parser.add_argument('--seed', type=int, required=False, default=None,
                        help="Random seed. Overrides train.random_state in the config and seeds "
                             "python/numpy/torch for reproducible multi-seed runs.")
    
    args = parser.parse_args()
    tsem(args.c, args.n, args.pw, args.t, args.seed)

if __name__ == "__main__":
    main()
