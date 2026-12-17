# QuDSeT: learning quantum-dot arrays from sets of charge-stability diagrams

Code companion to *Learning quantum dot arrays from sets of charge stability diagrams* (Kreft, van Nieuwenburg, Krzywda).

**QuDSeT** (Quantum Dot Set Transformer) takes the charge-stability diagrams (CSDs) of one device as a set and predicts charging energies \(E_c\), lever arms \(\alpha\), and tunnel couplings \(t_c\).

This repository holds the model, training and dataset-generation code, the paper JSON configs under `configs/`, and the scripts that rebuild the paper figures. **Trained weights and datasets used in the paper are available on Zenodo** ([DOI: 10.5281/zenodo.25245333](https://doi.org/10.5281/zenodo.25245333)); see [Data and checkpoints](#data-and-checkpoints).

## Quick start

```bash
./setup.sh          # Windows: setup.bat
source venv/bin/activate
```

Then either:

1. **Inspect published numbers** — download the Zenodo archives, unpack into the empty `datasets/` and `qudset_weights/` folders (see [Data and checkpoints](#data-and-checkpoints)), then open [`notebooks/paper_results.ipynb`](notebooks/paper_results.ipynb).
2. **Train or evaluate your own run** — point a config at a dataset and call `train_evaluate.py` (see [Train and evaluate](#train-and-evaluate)).

Python **3.9+** is required (3.11 or 3.12 recommended). The setup script creates `venv/`, installs [`requirements.txt`](requirements.txt) (CPU PyTorch by default), and checks that the core imports load. For CUDA:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cu124 ./setup.sh
```

Use this virtual environment as the Jupyter kernel when opening the notebooks.

## Where to go

| Goal | Start here |
|---|---|
| Recreate Figs. 3–9, 11 and Table VI | [`notebooks/paper_results.ipynb`](notebooks/paper_results.ipynb) |
| Figure-drawing code (one module per figure) | `src/figures/` |
| Shared loaders (checkpoints, devices, patches, QDarts re-sim) | `src/reporting/` |
| Model definition | `src/models/QDST.py` |
| Train / test a checkpoint | `python train_evaluate.py -c configs/model/<config>.json` |
| Generate a synthetic dataset | `python dataset_generation.py -c configs/data_generation/<config>.json` |
| Charge-stability simulator | `qdarts/` |
| Ad-hoc evaluation scratch pad | [`notebooks/example.ipynb`](notebooks/example.ipynb) |
| Larger devices via 3-dot patches (Figs. 4, 11) | `src/reporting/patches.py` |

## Repository layout

```
src/
  models/          QuDSeT and CNN / attention / decoder blocks
  figures/         one module per paper figure or table (compute + draw)
  reporting/       checkpoint loading, device I/O, patching, style helpers
  utilities/       datasets, training helpers, evaluation, CSD reconstruction
notebooks/
  paper_results.ipynb   end-to-end walkthrough of the main-text results
  example.ipynb         ad-hoc evaluation scratch pad
configs/           paper model + data-generation JSONs (tracked)
datasets/          empty slot ← unpack Zenodo datasets here
qudset_weights/    empty slot ← unpack Zenodo paper checkpoints here
paper_figures/     regenerated figure outputs (gitignored)
results_qdst/      optional local training runs (gitignored)
qdarts/            capacitance / tunneling CSD simulator
train_evaluate.py
dataset_generation.py
infer_csd.py
```

## Data and checkpoints

A fresh clone ships **empty** `datasets/` and `qudset_weights/` placeholders (only a short README in each). Weights and devices are large and gitignored — download them from the paper data release, then unpack so the paths below exist relative to the repository root.

> **Data release:** ([DOI: 10.5281/zenodo.25245333](https://doi.org/10.5281/zenodo.25245333))

```bash
# from the repository root — archives expand to the folder names in the tables below
unzip path/to/70-3L-N0-S1-mr-test-1k.zip -d datasets/
unzip path/to/70-3L-N0-S1-mr-test.zip     -d datasets/
unzip path/to/70-5IL-N0-S1.zip            -d datasets/
unzip path/to/70-3L-N0-S1__1.zip          -d datasets/   # Figs. 8–9 + N0 training
unzip path/to/70-3L-N2-S1__1.zip          -d datasets/   # N2 training (optional)
unzip path/to/70-4IL-N0-S1__1.zip         -d datasets/   # 4IL training (optional)

unzip path/to/70-3L-N0-S1.zip             -d qudset_weights/
unzip path/to/70-3L-N2-S1.zip             -d qudset_weights/
unzip path/to/70-3L-N0-S1_masked_3p.zip   -d qudset_weights/
unzip path/to/70-4IL-N0-S1.zip            -d qudset_weights/
unzip path/to/ABL-70-3L-N0-S1_ctx.zip     -d qudset_weights/
unzip path/to/ABL-pooled-70-3L-N0-S1.zip  -d qudset_weights/
```

### Checkpoints (`qudset_weights/`)

Each run directory contains at least `results.json`, `results_and_history.h5`, and the saved `*.pth`. Seeds used in the paper are **5, 13, and 42**.

| Folder under `qudset_weights/` | Role |
|---|---|
| `70-3L-N0-S1/` | QuDSeT-3L noiseless (Figs. 3, 6, 7; Table VI) — include `…-PE2D_seed*` runs for Table VI |
| `70-3L-N2-S1/` | QuDSeT-3L with N2 noise (Figs. 5, 6; Table VI) |
| `70-3L-N0-S1_masked_3p/` | Masked-input training (Fig. 6; Table VI) |
| `70-4IL-N0-S1/` | QuDSeT-4IL for five-dot patches (Figs. 4, 11) |
| `ABL-70-3L-N0-S1_ctx/` | No-context ablation (Table VI) |
| `ABL-pooled-70-3L-N0-S1/` | Pooled ablation (Table VI) |

### Datasets (`datasets/`)

| Path | Used by |
|---|---|
| `70-3L-N0-S1__1/cached.h5` | Table II corpus (45k devices); Figs. 8–9; also the N0 training corpus |
| `70-3L-N0-S1-mr-test-1k/` | Figs. 3, 6 (R² table), 7 — 1000 held-out devices |
| `70-3L-N0-S1-mr-test/` | Fig. 6 panels / scatters — 50-device prefix |
| `70-5IL-N0-S1/` | Figs. 4, 11 — five-dot set + 3-dot control |
| `70-3L-N2-S1__1/` | N2 training corpus (retrain only) |
| `70-4IL-N0-S1__1/` | 4IL training corpus (retrain only) |

### Configs (`configs/`)

Tracked in the repo. Model JSONs are the exact hyperparameters from the paper checkpoints (seed stripped from `model.name`; use `--seed`).

| Path | Purpose |
|---|---|
| `configs/model/qdst_3L_N0.json` | QuDSeT-3L noiseless (Figs. 3, 6, 7; Table VI) |
| `configs/model/qdst_3L_N0_PE2D.json` | Same + geometry PE (Table VI) |
| `configs/model/qdst_3L_N2.json` | QuDSeT-3L with N2 noise (Fig. 5; Table VI) |
| `configs/model/qdst_3L_N0_masked_3p.json` | Masked-input training (Fig. 6; Table VI) |
| `configs/model/qdst_4IL_N0.json` | QuDSeT-4IL five-dot patches (Figs. 4, 11) |
| `configs/model/qdst_3L_N0_abl_no_ctx.json` | No-context ablation (Table VI) |
| `configs/model/qdst_3L_N0_abl_pooled.json` | Pooled (8 seed vectors) ablation (Table VI) |
| `configs/data_generation/70-3L-N0-S1.json` | N0 3-dot corpus |
| `configs/data_generation/70-3L-N2-S1.json` | N2 noise corpus |
| `configs/data_generation/70-4IL-N0-S1.json` | 4IL / five-dot corpus |


## Recreate the paper results

### 1. Preferred path — the paper notebook

With the environment active and the Zenodo archives in place:

```bash
jupyter notebook notebooks/paper_results.ipynb
```

Each section imports one module from `src/figures/`, runs the published checkpoints on the published devices, writes arrays and a PDF under `paper_figures/<fig>/from_models/`, and shows the figure. There is no separate “rebuild from cache” step: compute and draw happen in the same call.

Device and seed knobs sit at the top of the notebook (`N_FIG3`, `SEEDS_FIG3`, …). Lower `N_*` to iterate; the paper values are documented in the notebook markdown.

You can also run a single figure from the shell:

```bash
python -m src.figures.fig03_cuts
python -m src.figures.table_vi
```

### 2. What each main figure needs

| Figure / table | Needs weights? | Needs which data? |
|---|---|---|
| Fig. 3 (adding cuts) | QuDSeT-3L-N0 (seeds 5, 13, 42) | `70-3L-N0-S1-mr-test-1k` |
| Fig. 4 (five-dot / 4IL) | QuDSeT-4IL-N0 | `70-5IL-N0-S1` |
| Fig. 5 (noisy gallery) | QuDSeT-3L-N2 | stored test split in the run’s HDF5 |
| Fig. 6 (masked) | 3L-N0, 3L-N2, masked-3p | `mr-test-1k` + `mr-test` |
| Fig. 7 (virtual gates) | QuDSeT-3L-N0 | `70-3L-N0-S1-mr-test-1k` |
| Fig. 8 (dataset hist.) | no | `70-3L-N0-S1__1/cached.h5` |
| Fig. 9 (noise levels) | no | cache + `configs/data_generation/70-3L-N0-S1.json` |
| Fig. 11 (subsystems) | QuDSeT-4IL-N0 | `70-5IL-N0-S1` |
| Table VI | several runs under `qudset_weights/` | stored test splits in each run |

Figs. 1–2 in the paper are TikZ schematics and are not produced by this repository.

### 3. Full pipeline (optional)

To regenerate data and retrain instead of using the released archives:

```bash
# Synthetic devices (example config name — use the released JSON)
python dataset_generation.py -c configs/data_generation/70-3L-N0-S1.json

# Train + evaluate (writes under paths.main_dir_results in the config)
python train_evaluate.py -c configs/model/qdst_3L_N0.json

# Same config, fixed seed (overrides train.random_state and renames the run)
python train_evaluate.py -c configs/model/qdst_3L_N0.json --seed 42
```

Exact flags and config field names are those used in the released JSONs. Retraining to match the paper numbers needs the same data corpus, seeds, and hyperparameters as in the data release.

## Train and evaluate

`train_evaluate.py` reads one model JSON: dataset path(s), result directory, task weights (`E_c`, `alpha`, `tc_meV`), image encoder, context encoder, and optimisation settings.

Typical workflow after setup:

1. Put a dataset under `datasets/<name>/` (folder of `datapoint_*/data.npz`, or a `cached.h5`).
2. Copy or edit a config under `configs/model/` so `paths.dataset_path` and `paths.main_dir_results` are correct.
3. Run `python train_evaluate.py -c configs/model/<config>.json`.

For interactive scoring of an existing run directory, see [`notebooks/example.ipynb`](notebooks/example.ipynb) and `src/utilities/eval.py`.

## Citation

If you use this code, please cite the paper and, if you use the datasets or trained weights, the data release.

```bibtex
@misc{kreft2026qudset,
  title         = {Learning Quantum Dot Arrays From Sets of Charge Stability Diagrams},
  author        = {Kreft, Bartosz and van Nieuwenburg, Evert and Krzywda, Jan A.},
  year          = {2026},
  eprint        = {2612.26880},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2612.26880}
}

@misc{kreft2026qudset_data,
  title     = {Datasets and trained weights for "Learning Quantum Dot Arrays From Sets of Charge Stability Diagrams"},
  author    = {Kreft, Bartosz and van Nieuwenburg, Evert and Krzywda, Jan A.},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25245333}
}
```

## License and contact

Code in this repository is licensed under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/)
(see [`LICENSE`](LICENSE)).

Datasets and trained weights on Zenodo
([DOI: 10.5281/zenodo.25245333](https://doi.org/10.5281/zenodo.25245333))
are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Non-commercial research use is welcome. For commercial use, contact the authors.
