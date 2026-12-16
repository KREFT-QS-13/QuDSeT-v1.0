"""Shared paths, palette and matplotlib style for the paper figures."""
from __future__ import annotations

import os

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

FS = 7
FS_SMALL = 6
COL_W = 3.375
PAGE_W = 7.0

TASKS = ("E_c", "alpha", "tc_meV")
TASK_TEX = {"E_c": r"$E_c$", "alpha": r"$\alpha$", "tc_meV": r"$t_c$"}

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
R2_CMAP = LinearSegmentedColormap.from_list(
    "r2", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)


def style() -> None:
    mpl.rcParams.update({
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
        "legend.fontsize": FS_SMALL, "font.family": "serif", "mathtext.fontset": "cm",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.5,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def paper_dir(folder: str) -> str:
    return os.path.join(repo_root(), "paper_figures", folder)


def paper_data(folder: str) -> str:
    """Default figure output dir: ``paper_figures/<folder>/from_models``."""
    return os.path.join(paper_dir(folder), "from_models")


def save(fig, out_dir: str, name: str = "fig") -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.pdf")
    fig.savefig(path)
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=200)
    print("wrote", path)


def elements(task: str, n: int = 3) -> list[tuple[int, int]]:
    if task == "alpha":
        return [(i, j) for i in range(n) for j in range(n)]
    k = 1 if task == "tc_meV" else 0
    return [(i, j) for i in range(n) for j in range(i + k, n)]


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan")


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))
