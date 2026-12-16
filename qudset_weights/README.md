# Paper checkpoints (from Zenodo)

This folder is empty in a fresh clone. Download the paper weights and unpack
here so each run directory sits directly under `qudset_weights/`.

| Folder after unpack | Used by |
|---|---|
| `70-3L-N0-S1/` | Figs. 3, 6, 7; Table VI (include `QDST-…_seed*` and `…-PE2D_seed*`) |
| `70-3L-N2-S1/` | Figs. 5, 6; Table VI |
| `70-3L-N0-S1_masked_3p/` | Fig. 6; Table VI |
| `70-4IL-N0-S1/` | Figs. 4, 11 |
| `ABL-70-3L-N0-S1_ctx/` | Table VI |
| `ABL-pooled-70-3L-N0-S1/` | Table VI |

Each run directory needs at least `*.pth`, `results.json`, and `results_and_history.h5`.
Seeds used in the paper are **5, 13, and 42**.

New training runs can still write under `results_qdst/` (see `configs/model/*.json`);
the figure modules only read this folder.
