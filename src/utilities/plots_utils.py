import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import json
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os
import h5py
import src.utilities.utils as u

def exp1_plot_mse_mae_r2(csv_path:str, system_name:str, output_path:str='Results/Figs', cmap:str='viridis', r2_amplitude:float=1e5, r2_scale:int=0.05, 
                         min_r2_color:str='#ffeda0', max_r2_color:str='#f03b20'):
    """
    Create a scatter plot of MSE vs MAE with point sizes proportional to R² values.
    
    Args:
        csv_path (str): Path to the CSV file containing model results
        system_name (str): Name of the system to filter models
        output_path (str, optional): Path to save the plot. If None, plot will be displayed
        cmap (str): Name of the colormap to use ('viridis', 'plasma', 'inferno', 'magma', 'cividis', 'dark_blue')
                   or 'custom' to use min_r2_color and max_r2_color
        r2_scale (float): Scaling factor for R² values to determine point sizes
        min_r2_color (str): Color for lowest R² value (hex code) when using custom colormap
        max_r2_color (str): Color for highest R² value (hex code) when using custom colormap
    """
    # Read the CSV file
    df = pd.read_csv(csv_path)
    df = df[df['model_name'].str.contains(system_name)]

    # Split data into two groups based on mode
    df_global = df[df['mode'].str.contains('True')]
    df_local = df[df['mode'].str.contains('False')]

    # Calculate averages for each group
    avg_global = {
        'MSE': df_global['MSE'].mean(),
        'MAE': df_global['MAE'].mean(),
        'R2': df_global['R2'].mean()
    }
    
    avg_local = {
        'MSE': df_local['MSE'].mean(),
        'MAE': df_local['MAE'].mean(),
        'R2': df_local['R2'].mean()
    }
    
    # Set the style
    # plt.style.use('ggplot')
    
    # Create the figure and axis
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create custom colormap if requested
    if cmap == 'custom':
        colors = [min_r2_color, max_r2_color]
        cmap = LinearSegmentedColormap.from_list('custom_cmap', colors)
    elif cmap == 'dark_blue':
        # Dark blue sequential colormap (no seaborn dependency)
        cmap = LinearSegmentedColormap.from_list(
            "dark_blue",
            ["#E6F2FF", "#7FB7FF", "#1F6FEB", "#0B2F6B"],
        )
    
    # Get global min and max R² values for consistent color scaling
    r2_min = min(df['R2'].min(), avg_global['R2'], avg_local['R2'])
    r2_max = max(df['R2'].max(), avg_global['R2'], avg_local['R2'])
    
    # Create scatter plots for each group
    scatter_global = ax.scatter(
        df_global['MSE'],
        df_global['MAE'],
        # s = r2_amplitude *np.exp(-df_global['R2'] * r2_amplitude),
        s = 500,
        alpha=0.8,
        c=df_global['R2'],
        cmap=cmap,
        marker='*',  # Star marker
        label='Global Capacitance Matrix',
        vmin=r2_min,
        vmax=r2_max
    )

    scatter_local = ax.scatter(
        df_local['MSE'],
        df_local['MAE'],
        # s= r2_amplitude * np.exp(-df_local['R2'] * r2_scale),
        s = 500,
        alpha=0.8,
        c=df_local['R2'],
        cmap=cmap,
        marker='p',  # Pentagon marker
        label='Local Capacitance Matrix',
        vmin=r2_min,
        vmax=r2_max
    )

    # Add average points
    ax.scatter(
        avg_global['MSE'],
        avg_global['MAE'],
        # s= r2_amplitude * np.exp(-avg_global['R2'] * r2_scale),
        s = 500,
        alpha=0.8,
        c=avg_global['R2'],
        cmap=cmap,
        marker='*',
        edgecolor='red',
        linewidth=2,
        label='Average GCM',
        vmin=r2_min,
        vmax=r2_max
    )

    ax.scatter(
        avg_local['MSE'],
        avg_local['MAE'],
        # s= r2_amplitude * np.exp(-avg_local['R2'] * r2_scale),
        s = 500,
        alpha=0.8,
        c=avg_local['R2'],
        cmap=cmap,
        marker='p',
        edgecolor='red',
        linewidth=2,
        label='Average LCM',
        vmin=r2_min,
        vmax=r2_max
    )
    
    # Add labels and title
    N,S = int(system_name.split('-')[1]), int(system_name.split('-')[2])
    K = N+S
    config_name = f'({K},{N},{S})'

    ax.set_xlabel('Mean Squared Error (MSE)', fontsize=20)
    ax.set_ylabel('Mean Absolute Error (MAE)', fontsize=20)
    ax.set_title(f'Model Performance: MSE vs MAE\nPoint size and color indicate R² value\nDevice: {config_name}', fontsize=20)
    
    # Set tick label font sizes
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.tick_params(axis='both', which='minor', labelsize=14)
    
    # Add colorbar
    cbar = plt.colorbar(scatter_global)
    cbar.set_label('R² Value', fontsize=20)
    cbar.ax.tick_params(labelsize=16)  # Set colorbar tick label size
    
    # Add model names as annotations
    for i, row in df.iterrows():
        ax.annotate(
            row['model_name'].split('-')[0],
            (row['MSE'], row['MAE']),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=12
        )
    
    # Add legend
    ax.legend(title='Capaciatance matrix type',
              loc='lower right', 
              markerscale=0.5,
              fontsize=16)
    
    # Add grid
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show the plot
    if output_path:
        output_path = output_path + f'/{config_name}_mse_mae_r2.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show() 

_SMALL_VALUE_AXIS_SCALE = 1e-4


def _fmt_error_metric(value: float) -> str:
    """Fixed-point for scaled targets, scientific for physical units near zero."""
    return f'{value:.4f}' if abs(value) >= 1e-4 else f'{value:.2e}'


def _axis_limits_for_element(true_vals, pred_vals, small_scale=_SMALL_VALUE_AXIS_SCALE):
    """Return (lo, hi, use_small_scale) for pred-vs-true subplot axes."""
    true_vals = np.asarray(true_vals, dtype=float)
    pred_vals = np.asarray(pred_vals, dtype=float)
    data_lo = min(np.nanmin(true_vals), np.nanmin(pred_vals))
    data_hi = max(np.nanmax(true_vals), np.nanmax(pred_vals))
    use_small_scale = np.nanmax(np.abs(true_vals)) < small_scale
    if not use_small_scale:
        return data_lo, data_hi, False

    span = max(data_hi - data_lo, small_scale)
    center = 0.5 * (data_hi + data_lo)
    margin = 0.05 * span
    lo = center - 0.5 * span - margin
    hi = center + 0.5 * span + margin
    if hi - lo < small_scale:
        lo = center - 0.5 * small_scale
        hi = center + 0.5 * small_scale
    return lo, hi, True


def plot_prediction_vs_true_matrix_elements(targets, outputs, save_dir, task_name:str,
                                             figsize_per_subplot=(6, 6), 
                                             alpha=0.6, s=20, 
                                             plotname:str='prediction_vs_true_matrix_elements',
                                             add_diagonal=True,
                                             show_metrics=True,
                                             suptitle_fontsize=18,
                                             title_fontsize=12,
                                             small_value_scale=_SMALL_VALUE_AXIS_SCALE):
    """
    Create element-wise scatter plots of predicted vs true values for each output element.
    If output_dim is a perfect square, layout is a matrix grid with (i,j) labels; otherwise
    a flat grid with element index k. One subplot per output dimension.
    
    Args:
        targets (np.array): True values, shape (N, output_dim)
        outputs (np.array): Predicted values, shape (N, output_dim)
        save_dir (str): Directory to save the plot (None to display)
        figsize_per_subplot (tuple): Figure size per subplot (width, height)
        alpha (float): Transparency of scatter points (0-1)
        s (float): Size of scatter points
        plotname (str): Name for the saved plot file
        add_diagonal (bool): Whether to add diagonal reference line (y=x)
        show_metrics (bool): Whether to show metrics in title (Pearson, R², MSE, MAE)
        small_value_scale (float): When max |true| for an element is below this value,
            axis limits are expanded to at least this scale so tick labels stay readable.
    
    Returns:
        None
    """
    # Ensure inputs are numpy arrays
    targets = np.array(targets).squeeze()
    outputs = np.array(outputs).squeeze()
    
    # Validate shapes
    if targets.shape != outputs.shape:
        raise ValueError(f"Shapes must match: targets {targets.shape} vs outputs {outputs.shape}")
    
    if len(targets.shape) != 2:
        raise ValueError(f"Expected 2D arrays (N, output_dim), got shape {targets.shape}")
    
    num_samples, output_dim = targets.shape
    
    # Grid layout: square matrix if output_dim is a perfect square, else flat grid
    num_dots = int(np.sqrt(output_dim))
    is_square = (num_dots * num_dots == output_dim)
    if is_square:
        nrows, ncols = num_dots, num_dots
        targets_2d = targets.reshape(num_samples, num_dots, num_dots)
        outputs_2d = outputs.reshape(num_samples, num_dots, num_dots)
    else:
        ncols = int(np.ceil(np.sqrt(output_dim)))
        nrows = int(np.ceil(output_dim / ncols))
        targets_2d = targets
        outputs_2d = outputs

    fig_width = figsize_per_subplot[0] * ncols
    fig_height = figsize_per_subplot[1] * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height))
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])

    scatter_color = '#2E86AB'
    diagonal_color = '#D62828'
    edge_color = '#1B263B'

    for k in range(output_dim):
        if is_square:
            i, j = k // num_dots, k % num_dots
            ax = axes[i, j]
            true_vals = targets_2d[:, i, j]
            pred_vals = outputs_2d[:, i, j]
            elem_label = f'({i},{j})'
        else:
            i, j = k // ncols, k % ncols
            ax = axes[i, j]
            true_vals = targets_2d[:, k]
            pred_vals = outputs_2d[:, k]
            elem_label = str(k)

        ax.scatter(true_vals, pred_vals, alpha=alpha, s=s,
                  c=scatter_color, edgecolors=edge_color,
                  linewidth=0.5, zorder=2)
        pearson_corr, pearson_p = pearsonr(true_vals, pred_vals)

        if show_metrics:
            r2 = r2_score(true_vals, pred_vals)
            mse = mean_squared_error(true_vals, pred_vals)
            mae = mean_absolute_error(true_vals, pred_vals)
            title = f'Element {elem_label}\n'
            title += f'Pearson: {pearson_corr:.3f} | R²: {r2:.3f}\n'
            title += f'MSE: {_fmt_error_metric(mse)} | MAE: {_fmt_error_metric(mae)}'
        else:
            title = f'Element {elem_label}\nPearson: {pearson_corr:.3f}'

        ax.set_title(title, fontsize=title_fontsize, fontweight='bold', pad=2)
        if j % ncols == 0:
            ax.set_ylabel('Predicted Value', fontsize=11, fontweight='medium')
        if i % nrows == nrows - 1:
            ax.set_xlabel('True Value', fontsize=11, fontweight='medium')
        ax.tick_params(axis='both', which='major', labelsize=10)
        ax.tick_params(axis='both', which='minor', labelsize=8)

        lo, hi, use_small_scale = _axis_limits_for_element(
            true_vals, pred_vals, small_scale=small_value_scale,
        )
        if add_diagonal:
            ax.plot([lo, hi], [lo, hi],
                   color=diagonal_color, linestyle='--', linewidth=2.5,
                   alpha=0.85, label='Perfect prediction', zorder=1)
            if i == 0 and j == 0:
                ax.legend(fontsize=8, loc='best', framealpha=0.9,
                        edgecolor='gray', fancybox=True)
        if use_small_scale:
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.ticklabel_format(style='sci', axis='both', scilimits=(0, 0))
        ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.8, color='gray', zorder=0)
        ax.set_aspect('equal', adjustable='box')
        ax.set_facecolor('#FAFAFA')

    # Hide unused subplots when output_dim < nrows * ncols
    for k in range(output_dim, nrows * ncols):
        axes.flat[k].set_visible(False)

    # Add overall title with larger font
    fig.suptitle(f'{task_name}: Predicted vs True Values for Each Matrix Element \n MSE={_fmt_error_metric(mean_squared_error(targets, outputs))}, MAE={_fmt_error_metric(mean_absolute_error(targets, outputs))}, R2={r2_score(targets, outputs):.4f}', 
                 fontsize=suptitle_fontsize, fontweight='bold', y=0.945)
    
    # Adjust spacing for better readability
    plt.tight_layout(rect=[0, 0, 1, 0.98], pad=1.0)
    # Make subplots have less space between them
    plt.subplots_adjust(wspace=0.2, hspace=0.45)
    # Save or display
    if save_dir is not None:
        u.ensure_dir_exists(save_dir)
        output_path = save_dir + f'/{plotname}.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Matrix element-wise prediction plot saved to {output_path}")
    else:
        plt.show()


def aggregate_metrics_from_results_h5(
    datasets,
    target: str,
    seeds,
    results_root: str = "results_mlp/results_mlp",
    use_ctx: bool = True,
    require_all_seeds: bool = False,
    verbose: bool = True,
):
    """
    Aggregate MSE/MAE/R2 across seeds for each dataset by reading
    `results_and_history.h5` produced by `save_results_and_history` in
    `src/utilities/model_utils.py`.

    Expected on-disk layout:
      {results_root}/{target}/{dataset}/{run_dir}/results_and_history.h5

    Where `run_dir` name includes `_{seed}_` and either `_ctx_` or `_noctx_`.

    Args:
        datasets: Iterable of dataset names (e.g., ['N0-90', 'N0-65', ...]).
        target: Target name (e.g., 'alpha', 'kappa', 'tc', 'Ec').
        seeds: Iterable of ints (e.g., [5, 13, 42]).
        results_root: Root results directory (default `results_mlp/results_mlp`).
        use_ctx: If True, only use runs with `_ctx_` in folder name; else `_noctx_`.
        require_all_seeds: If True, raise if any dataset is missing any seed.

    Returns:
        stats: dict with keys:
          - 'mse'/'mae'/'r2': list of (mean, std) aligned with `datasets`
          - 'per_seed': nested dict[dataset][seed] -> {'mse','mae','r2','run_dir','h5_path'}
    """
    ctx_token = "_ctx_" if use_ctx else "_noctx_"
    stats = {"mse": [], "mae": [], "r2": [], "per_seed": {}}

    for dataset in datasets:
        dataset_dir = os.path.join(results_root, target, dataset)
        if not os.path.isdir(dataset_dir):
            if require_all_seeds:
                raise FileNotFoundError(f"Missing dataset directory: {dataset_dir}")
            stats["mse"].append((np.nan, np.nan))
            stats["mae"].append((np.nan, np.nan))
            stats["r2"].append((np.nan, np.nan))
            stats["per_seed"].setdefault(dataset, {})
            continue

        try:
            run_dirs = [
                d for d in os.listdir(dataset_dir)
                if os.path.isdir(os.path.join(dataset_dir, d)) and ctx_token in d
            ]
        except FileNotFoundError:
            run_dirs = []

        stats["per_seed"].setdefault(dataset, {})
        mse_list, mae_list, r2_list = [], [], []

        for seed in seeds:
            seed_token = f"_{seed}_"
            matches = [d for d in run_dirs if seed_token in d]
            if not matches:
                if require_all_seeds:
                    raise FileNotFoundError(
                        f"Missing run dir for dataset={dataset}, seed={seed}, ctx={use_ctx} under {dataset_dir}"
                    )
                if verbose:
                    print(f"[aggregate_metrics_from_results_h5] Missing run for dataset={dataset}, seed={seed}, ctx={use_ctx}")
                continue

            # If multiple runs exist for same seed, pick the lexicographically latest
            # (timestamps in folder names make this usually the newest).
            run_dir = sorted(matches)[-1]
            h5_path = os.path.join(dataset_dir, run_dir, "results_and_history.h5")
            if not os.path.exists(h5_path):
                if require_all_seeds:
                    raise FileNotFoundError(f"Missing H5 file: {h5_path}")
                if verbose:
                    print(f"[aggregate_metrics_from_results_h5] Missing file: {h5_path}")
                continue

            try:
                with h5py.File(h5_path, "r") as f:
                    # Saved by save_results_and_history(): predictions/targets and predictions/outputs
                    y_true = np.array(f["predictions"]["targets"])
                    y_pred = np.array(f["predictions"]["outputs"])

                if len(y_true) == 0 or len(y_pred) == 0:
                    raise ValueError("Empty predictions/targets or predictions/outputs.")

                y_true_flat = y_true.reshape(len(y_true), -1)
                y_pred_flat = y_pred.reshape(len(y_pred), -1)

                mse_val = float(mean_squared_error(y_true_flat, y_pred_flat))
                mae_val = float(mean_absolute_error(y_true_flat, y_pred_flat))
                r2_val = float(r2_score(y_true_flat, y_pred_flat))
            except Exception as e:
                if require_all_seeds:
                    raise
                if verbose:
                    print(f"[aggregate_metrics_from_results_h5] Skipping dataset={dataset}, seed={seed} due to error: {type(e).__name__}: {e}")
                continue

            stats["per_seed"][dataset][int(seed)] = {
                "mse": mse_val,
                "mae": mae_val,
                "r2": r2_val,
                "run_dir": run_dir,
                "h5_path": h5_path,
            }

            mse_list.append(mse_val)
            mae_list.append(mae_val)
            r2_list.append(r2_val)

        if require_all_seeds and len(mse_list) != len(list(seeds)):
            raise RuntimeError(f"Not all seeds were collected for dataset={dataset}.")

        if len(mse_list) == 0:
            stats["mse"].append((np.nan, np.nan))
            stats["mae"].append((np.nan, np.nan))
            stats["r2"].append((np.nan, np.nan))
        else:
            stats["mse"].append((float(np.mean(mse_list)), float(np.std(mse_list))))
            stats["mae"].append((float(np.mean(mae_list)), float(np.std(mae_list))))
            stats["r2"].append((float(np.mean(r2_list)), float(np.std(r2_list))))

    return stats


def plot_aggregated_metrics_vs_datasets(
    datasets,
    stats: dict,
    target: str | None = None,
    use_ctx: bool | None = None,
    save_dir: str | None = None,
    filename: str = "aggregated_metrics_vs_datasets.png",
    figsize=(12, 10),
    title: str | None = None,
):
    """
    Plot aggregated metrics (mean ± std across seeds) vs datasets in three subplots.

    Args:
        datasets: Iterable of dataset names (x-axis categories).
        stats: Output dict from `aggregate_metrics_from_results_h5`.
        target: Optional label to include in the title.
        use_ctx: Optional label to include in the title.
        save_dir: If provided, saves the figure there; otherwise shows it.
        filename: Output filename when saving.
        figsize: Matplotlib figsize.
        title: Optional explicit title (overrides auto title).
    """
    datasets = list(datasets)
    x = np.arange(len(datasets))

    def _extract(metric: str):
        vals = stats.get(metric, [])
        means = [v[0] if isinstance(v, (list, tuple)) and len(v) >= 1 else np.nan for v in vals]
        stds = [v[1] if isinstance(v, (list, tuple)) and len(v) >= 2 else np.nan for v in vals]
        # Ensure alignment with datasets length
        if len(means) < len(datasets):
            means = means + [np.nan] * (len(datasets) - len(means))
            stds = stds + [np.nan] * (len(datasets) - len(stds))
        return np.array(means[: len(datasets)], dtype=float), np.array(stds[: len(datasets)], dtype=float)

    mse_mean, mse_std = _extract("mse")
    mae_mean, mae_std = _extract("mae")
    r2_mean, r2_std = _extract("r2")

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    series = [
        ("MSE", mse_mean, mse_std, "#2E86AB"),
        ("MAE", mae_mean, mae_std, "#F18F01"),
        ("R²", r2_mean, r2_std, "#3D9970"),
    ]

    for i, (ax, (label, mean, std, color)) in enumerate(zip(axes, series)):
        ax.errorbar(
            x,
            mean,
            yerr=std,
            fmt="o-",
            color=color,
            ecolor=color,
            elinewidth=2,
            capsize=5,
            markersize=6,
        )
        ax.set_title(label, fontsize=18)
        ax.set_xticks(x)
        if i < len(series) - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xticklabels(datasets, rotation=25, ha="right")
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[1].set_ylabel("Value", fontsize=12)

    if title is None:
        parts = ["Aggregated metrics vs datasets"]
        if target is not None:
            parts.append(f"target={target}")
        if use_ctx is not None:
            parts.append("ctx" if use_ctx else "noctx")
        title = " | ".join(parts)

    fig.suptitle(title, fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_dir is not None:
        u.ensure_dir_exists(save_dir)
        out_path = os.path.join(save_dir, filename)
        plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"Saved aggregated metrics plot to {out_path}")
    else:
        plt.show()


def plot_aggregated_metrics_vs_datasets_for_targets(
    datasets,
    targets,
    seeds,
    results_root: str = "results_mlp/results_mlp",
    use_ctx: bool = True,
    require_all_seeds: bool = False,
    save_dir: str | None = None,
    filename: str = "aggregated_metrics_vs_datasets_all_targets.png",
    figsize=(9.2, 5.2),
    title: str | None = None,
    verbose: bool = True,
    show_points: bool = True,
):
    """
    Convenience helper: aggregate (mean±std across seeds) and plot metrics vs datasets
    for multiple targets on the same figure.

    Produces a compact 3-row plot (MSE/MAE/R²) where each row overlays one line per
    target using a colorblind-friendly palette.
    """
    datasets = list(datasets)
    targets = list(targets)
    x = np.arange(len(datasets))

    # Scientific/paper-ready styling (local to this figure).
    sci_rc = {
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.width": 0.8,
        "ytick.minor.width": 0.8,
        "legend.fontsize": 10,
        "legend.title_fontsize": 10,
        "savefig.dpi": 300,
    }
    with mpl.rc_context(sci_rc):
        # Okabe-Ito colorblind-friendly palette (subset; cycles if needed).
        palette = [
            "#0072B2",  # blue
            "#D55E00",  # vermillion
            "#009E73",  # bluish green
            "#CC79A7",  # reddish purple
            "#E69F00",  # orange
            "#56B4E9",  # sky blue
            "#F0E442",  # yellow
            "#000000",  # black
        ]
        # Distinct marker shapes to disambiguate targets (also works in grayscale).
        markers = ["o", "s", "H", "D", "v", "X", "^", "*"]

        metric_order = [("mse", "MSE"), ("mae", "MAE"), ("r2", "R²")]
        fig, axes = plt.subplots(
            len(metric_order),
            1,
            figsize=figsize,
            sharex=True,
            gridspec_kw={"hspace": 0.08},
        )
        if len(metric_order) == 1:
            axes = [axes]

        # Label each row by metric (on y-axis) to avoid per-axis titles.
        ylabels = {
            "mse": "MSE",
            "mae": "MAE",
            "r2": "R²",
        }
        for ax, (metric_key, metric_label) in zip(axes, metric_order):
            ax.set_ylabel(ylabels.get(metric_key, metric_label), fontsize=11)
            ax.tick_params(top=True, right=True)
            for spine in ax.spines.values():
                spine.set_visible(True)

        for t_i, target in enumerate(targets):
            stats = aggregate_metrics_from_results_h5(
                datasets=datasets,
                target=target,
                seeds=seeds,
                results_root=results_root,
                use_ctx=use_ctx,
                require_all_seeds=require_all_seeds,
                verbose=verbose,
            )

            color = palette[t_i % len(palette)]
            linestyle = "-"  # keep style consistent across targets
            marker = markers[t_i % len(markers)] if show_points else None

            for ax, (metric_key, metric_label) in zip(axes, metric_order):
                vals = stats.get(metric_key, [])
                means = np.array(
                    [v[0] if isinstance(v, (list, tuple)) and len(v) >= 1 else np.nan for v in vals],
                    dtype=float,
                )
                stds = np.array(
                    [v[1] if isinstance(v, (list, tuple)) and len(v) >= 2 else np.nan for v in vals],
                    dtype=float,
                )
                if len(means) < len(datasets):
                    means = np.pad(means, (0, len(datasets) - len(means)), constant_values=np.nan)
                    stds = np.pad(stds, (0, len(datasets) - len(stds)), constant_values=np.nan)
                means = means[: len(datasets)]
                stds = stds[: len(datasets)]

                ax.plot(
                    x,
                    means,
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=2.0,
                    markersize=6,
                    color=color,
                    markerfacecolor="white",
                    markeredgewidth=1.1,
                    label=str(target),
                )
                ax.fill_between(
                    x,
                    means - stds,
                    means + stds,
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )
                ax.grid(True, linestyle="-", alpha=0.12)

        # Improve y-axes: sensible limits + clearer tick formatting.
        for ax, (metric_key, _) in zip(axes, metric_order):
            ymins, ymaxs = [], []
            for line in ax.get_lines():
                y = np.asarray(line.get_ydata(), dtype=float)
                y = y[np.isfinite(y)]
                if y.size:
                    ymins.append(float(np.min(y)))
                    ymaxs.append(float(np.max(y)))

            if ymins and ymaxs:
                y_min, y_max = min(ymins), max(ymaxs)
                if np.isfinite(y_min) and np.isfinite(y_max):
                    pad = 0.06 * (y_max - y_min) if y_max > y_min else (0.06 * abs(y_max) if y_max != 0 else 0.1)
                    if metric_key in ("mse", "mae"):
                        ax.set_ylim(max(0.0, y_min - pad), y_max + pad)
                        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
                    elif metric_key == "r2":
                        lo = max(-1.0, y_min - pad)
                        hi = min(1.0, y_max + pad)
                        if y_min >= 0.0 and y_max <= 1.0:
                            lo = max(0.0, lo)
                            hi = min(1.0, hi)
                        ax.set_ylim(lo, hi)

            ax.minorticks_on()
            ax.grid(True, which="minor", linestyle=":", alpha=0.10)

        axes[-1].set_xticks(x)
        axes[-1].set_xticklabels(datasets, rotation=15, ha="right", fontsize=10)
        axes[-1].set_xlabel("")

        if title:
            fig.suptitle(title, fontsize=11, y=0.99)

        # Legend on the right, next to the first panel.
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            ctx_lbl = "ctx" if use_ctx else "noctx"
            leg = axes[0].legend(
                handles,
                labels,
                loc="upper left",
                bbox_to_anchor=(1.01, 1.0),
                frameon=True,
                title=f"Target ({ctx_lbl})",
            )
            leg.get_frame().set_edgecolor("0.25")
            leg.get_frame().set_linewidth(1.0)
            leg.get_frame().set_alpha(1.0)
            fig.subplots_adjust(left=0.08, right=0.80, top=0.98, bottom=0.14, hspace=0.08)
        else:
            fig.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.14, hspace=0.08)

        if save_dir is not None:
            u.ensure_dir_exists(save_dir)
            out_path = os.path.join(save_dir, filename)
            plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
            plt.close()
            print(f"Saved aggregated metrics plot (all targets) to {out_path}")
        else:
            plt.show()

 

# Shared styling for partial-information (4 vs 6 cuts) comparison plots.
_PARTIAL_INFO_METRIC_STYLE = {
    "mean_r2": {"color": "#0072B2", "label": r"Mean $R^2$", "marker": "o"},
    "non_neighbor": {"color": "#D55E00", "label": r"Non-nearest-neighbor $R^2$", "marker": "s"},
}
_PARTIAL_INFO_CATEGORY_STYLE = {
    "partial": {"label": "N0-90", "hatch": "///"},
    "full": {"label": "N0-90-full", "hatch": ""},
}
_PARTIAL_INFO_FONT = {
    "title": 10,
    "axis_label": 9,
    "tick": 8,
    "legend": 8,
    "value": 8,
}
_PARTIAL_INFO_RC = {
    "font.family": "serif",
    "font.size": _PARTIAL_INFO_FONT["tick"],
    "axes.labelsize": _PARTIAL_INFO_FONT["axis_label"],
    "axes.titlesize": _PARTIAL_INFO_FONT["title"],
    "axes.linewidth": 0.8,
    "axes.unicode_minus": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.fontsize": _PARTIAL_INFO_FONT["legend"],
    "mathtext.fontset": "dejavuserif",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def _style_partial_info_axis(ax):
    ax.tick_params(top=True, right=True, which="both", labelsize=_PARTIAL_INFO_FONT["tick"])
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("0.15")


def _style_partial_info_legend(legend):
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_linewidth(0.8)
    frame.set_edgecolor("0.15")
    frame.set_alpha(1.0)


def _save_partial_info_figure(fig, save_dir, filename, show):
    if save_dir is not None:
        u.ensure_dir_exists(save_dir)
        out_path = os.path.join(save_dir, filename)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        plt.close(fig)
        print(f"Saved figure to {out_path}")
    else:
        plt.show()
_PROPERTY_ALIASES = {
    "tc": "tc_meV",
    "kappa": "Kappa_matrix",
    "ec": "E_c",
    "e_c": "E_c",
}


def _normalize_property_name(property_name: str) -> str:
    key = property_name.strip()
    return _PROPERTY_ALIASES.get(key.lower(), key)


def resolve_h5_path(path: str) -> str:
    if path.endswith(".h5"):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"H5 file not found: {path}")
        return path
    h5_path = os.path.join(path, "results_and_history.h5")
    if not os.path.isfile(h5_path):
        raise FileNotFoundError(f"H5 file not found: {h5_path}")
    return h5_path


def load_task_predictions_from_h5(h5_path: str, property_name: str):
    property_name = _normalize_property_name(property_name)
    with h5py.File(h5_path, "r") as f:
        preds = f["predictions"]
        task_key = f"targets_{property_name}"
        if task_key in preds:
            targets = np.array(preds[f"targets_{property_name}"])
            outputs = np.array(preds[f"outputs_{property_name}"])
        elif "targets" in preds and property_name in ("targets", "outputs"):
            raise ValueError(
                "Single-task H5 expects a concrete property name, not 'targets'/'outputs'."
            )
        elif "targets" in preds:
            # Single-task run: only one target stored as predictions/targets.
            targets = np.array(preds["targets"])
            outputs = np.array(preds["outputs"])
        else:
            available = [
                k.replace("targets_", "")
                for k in preds.keys()
                if k.startswith("targets_")
            ]
            raise KeyError(
                f"Property {property_name!r} not found in {h5_path}. "
                f"Available tasks: {available}"
            )
    return property_name, np.asarray(targets), np.asarray(outputs)


def list_h5_prediction_tasks(h5_path: str) -> list[str]:
    """Task names that have stored predictions in a run's results_and_history.h5.

    Empty for single-task runs, which store ``predictions/targets`` without a
    task suffix; the task name must then come from the run metadata.
    """
    with h5py.File(h5_path, "r") as f:
        preds = f["predictions"]
        return sorted(
            k.replace("targets_", "") for k in preds.keys() if k.startswith("targets_")
        )


def load_test_metrics_from_h5(h5_path: str, property_name: str) -> dict:
    """Load test-split MSE/MAE/R² saved during training (matches scatter-plot totals)."""
    property_name = _normalize_property_name(property_name)
    with h5py.File(h5_path, "r") as f:
        task_group = f.get(f"metrics/test/{property_name}")
        if task_group is None:
            # Single-task runs store test metrics directly under metrics/test.
            task_group = f["metrics/test"]
        if "MSE" not in task_group:
            raise KeyError(f"No stored test metrics for {property_name!r} in {h5_path}")
        return {
            "mse": float(task_group["MSE"][()]),
            "mae": float(task_group["MAE"][()]),
            "r2": float(task_group["R2"][()]),
        }


def _grid_side_length(n_dots: int) -> int:
    n_side = int(np.sqrt(n_dots))
    if n_side * n_side != n_dots:
        raise ValueError(
            f"Expected dots on a square grid, got n_dots={n_dots}. "
            "Non-nearest-neighbor classification requires n_dots = k^2."
        )
    return n_side


def _dot_grid_labels(n_dots: int) -> list[str]:
    """Row/col grid coordinates for dot indices, e.g. 00, 01, 10, 11."""
    n_side = _grid_side_length(n_dots)
    return [f"{i // n_side}{i % n_side}" for i in range(n_dots)]


def _are_grid_neighbors(i: int, j: int, n_dots: int) -> bool:
    """
    True if dots i and j share an edge on a 2D square grid.

    Layout for 4 dots (row-major):
        0 -- 1
        |      |
        2 -- 3
    """
    n_side = _grid_side_length(n_dots)
    ri, ci = divmod(i, n_side)
    rj, cj = divmod(j, n_side)
    return abs(ri - rj) + abs(ci - cj) == 1


def _element_index_map(property_name: str, n_dots: int):
    """Map each flattened output index to matrix coordinates (i, j)."""
    if property_name == "tc_meV":
        tri_i, tri_j = np.triu_indices(n_dots, k=1)
    elif property_name == "E_c":
        tri_i, tri_j = np.triu_indices(n_dots, k=0)
    else:
        return [(i, j) for i in range(n_dots) for j in range(n_dots)]
    return [(int(tri_i[k]), int(tri_j[k])) for k in range(len(tri_i))]


def _infer_n_dots_from_predictions(property_name: str, output_dim: int) -> int:
    try:
        return u.infer_n_dots(output_dim, property_name)
    except ValueError:
        n = int(np.sqrt(output_dim))
        if n * n == output_dim:
            return n
        raise


def _build_r2_matrix(r2_per_element: np.ndarray, property_name: str, n_dots: int) -> np.ndarray:
    r2_mat = np.full((n_dots, n_dots), np.nan, dtype=float)
    coords = _element_index_map(property_name, n_dots)
    if len(coords) != len(r2_per_element):
        raise ValueError(
            f"Expected {len(coords)} per-element R² values for {property_name!r}, "
            f"got {len(r2_per_element)}."
        )
    for (i, j), r2_val in zip(coords, r2_per_element):
        r2_mat[i, j] = r2_val
        if i != j:
            r2_mat[j, i] = r2_val
    return r2_mat


def _non_neighbor_mask(n_dots: int, property_name: str) -> np.ndarray:
    mask = np.zeros((n_dots, n_dots), dtype=bool)
    coords = _element_index_map(property_name, n_dots)
    for i, j in coords:
        if i != j and not _are_grid_neighbors(i, j, n_dots):
            mask[i, j] = True
            mask[j, i] = True
    return mask


def load_partial_information_metrics(
    path: str,
    property_name: str,
    category_label: str | None = None,
) -> dict:
    """
    Load per-element R² metrics for one run (4-cut or 6-cut) from results_and_history.h5.

    Args:
        path: Run directory or direct path to results_and_history.h5.
        property_name: Task/property name (e.g. 'tc_meV', 'alpha', 'E_c').
        category_label: Optional label stored in the returned dict (e.g. 'partial', 'full').

    Returns:
        dict with targets, outputs, per-element and matrix R², plus summary means.
    """
    h5_path = resolve_h5_path(path)
    property_name, targets, outputs = load_task_predictions_from_h5(h5_path, property_name)
    if targets.ndim != 2 or outputs.ndim != 2:
        raise ValueError(f"Expected 2D targets/outputs, got {targets.shape} / {outputs.shape}")
    if targets.shape != outputs.shape:
        raise ValueError(f"Shape mismatch: targets {targets.shape} vs outputs {outputs.shape}")

    n_dots = _infer_n_dots_from_predictions(property_name, targets.shape[1])
    r2_per_element = r2_score(targets, outputs, multioutput="raw_values")
    r2_matrix = _build_r2_matrix(r2_per_element, property_name, n_dots)
    nn_mask = _non_neighbor_mask(n_dots, property_name)

    nn_indices = [k for k, (i, j) in enumerate(_element_index_map(property_name, n_dots)) if nn_mask[i, j]]
    mean_r2 = float(np.mean(r2_per_element))
    mean_r2_non_neighbor = (
        float(np.mean(r2_per_element[nn_indices])) if nn_indices else float("nan")
    )
    try:
        test_metrics = load_test_metrics_from_h5(h5_path, property_name)
        mse = test_metrics["mse"]
        mae = test_metrics["mae"]
        r2 = test_metrics["r2"]
    except (KeyError, OSError):
        mse = float(mean_squared_error(targets, outputs))
        mae = float(mean_absolute_error(targets, outputs))
        r2 = float(r2_score(targets, outputs))

    return {
        "property": property_name,
        "category": category_label,
        "h5_path": h5_path,
        "n_dots": n_dots,
        "targets": targets,
        "outputs": outputs,
        "r2_per_element": r2_per_element,
        "r2_matrix": r2_matrix,
        "non_neighbor_mask": nn_mask,
        "mean_r2": mean_r2,
        "mean_r2_non_neighbor": mean_r2_non_neighbor,
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "dot_labels": _dot_grid_labels(n_dots),
    }


def load_partial_information_comparison(
    paths_by_category: dict[str, str],
    property_name: str,
) -> dict:
    """
    Load partial-information metrics for multiple cut-count conditions.

    Typical usage compares 4-cut (partial) and 6-cut (full) runs:
        data = load_partial_information_comparison(
            {"partial": "results_qdst/multi_task/N0-90/<run_dir>",
             "full": "results_qdst/multi_task/N0-90-full/<run_dir>"},
            property_name="tc_meV",
        )

    Returns:
        dict consumed by `bar_plot_partial_information` and
        `heatmap_matrix_elements_partial_information`.
    """
    if not paths_by_category:
        raise ValueError("paths_by_category must contain at least one category path.")

    categories = {}
    property_name = _normalize_property_name(property_name)
    n_dots = None
    nn_mask = None
    dot_labels = None

    for category_key, run_path in paths_by_category.items():
        entry = load_partial_information_metrics(run_path, property_name, category_label=category_key)
        if entry["property"] != property_name:
            property_name = entry["property"]
        if n_dots is None:
            n_dots = entry["n_dots"]
            nn_mask = entry["non_neighbor_mask"]
            dot_labels = entry["dot_labels"]
        elif entry["n_dots"] != n_dots:
            raise ValueError(
                f"Inconsistent n_dots across categories: {n_dots} vs {entry['n_dots']}"
            )
        categories[category_key] = entry

    return {
        "property": property_name,
        "n_dots": n_dots,
        "non_neighbor_mask": nn_mask,
        "dot_labels": dot_labels,
        "categories": categories,
        "metric_style": _PARTIAL_INFO_METRIC_STYLE,
        "category_style": _PARTIAL_INFO_CATEGORY_STYLE,
    }


def bar_plot_partial_information(
    data: dict,
    save_dir: str,
    filename: str = "bar_plot_partial_information.pdf",
    figsize=(3.5, 2.8),
    title: str | None = None,
):
    """
    Bar plot comparing mean R² and non-nearest-neighbor R² across cut-count conditions.

    Expects `data` from `load_partial_information_comparison` with two categories
    (typically 'partial' for 4 cuts and 'full' for 6 cuts).
    """
    categories = data["categories"]
    category_keys = list(categories.keys())
    if len(category_keys) != 2:
        raise ValueError(
            f"bar_plot_partial_information expects exactly 2 categories, got {len(category_keys)}."
        )

    metric_keys = ("mean_r2", "non_neighbor")
    metric_values = {
        "mean_r2": "mean_r2",
        "non_neighbor": "mean_r2_non_neighbor",
    }

    

    x = np.arange(len(category_keys))
    width = 0.34
    offsets = {"mean_r2": -width / 2, "non_neighbor": width / 2}

    with mpl.rc_context(_PARTIAL_INFO_RC):
        fig, ax = plt.subplots(figsize=figsize)
        _style_partial_info_axis(ax)

        for metric_key in metric_keys:
            style = _PARTIAL_INFO_METRIC_STYLE[metric_key]
            values = [categories[cat][metric_values[metric_key]] for cat in category_keys]
         
            values = [max(0.0, val) for val in values]
            bars = ax.bar(
                x + offsets[metric_key],
                values,
                width=width,
                color=style["color"],
                edgecolor="0.25",
                linewidth=0.6,
                label=style["label"],
                zorder=3,
            )
            for bar, cat in zip(bars, category_keys):
                bar.set_hatch(_PARTIAL_INFO_CATEGORY_STYLE.get(cat, {}).get("hatch", ""))
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.015,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=_PARTIAL_INFO_FONT["value"],
                    zorder=5,
                )
                ax.plot(
                    bar.get_x() + bar.get_width() / 2,
                    val,
                    marker=style["marker"],
                    markersize=5,
                    markerfacecolor="white",
                    markeredgecolor=style["color"],
                    markeredgewidth=1.0,
                    linestyle="none",
                    zorder=4,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [_PARTIAL_INFO_CATEGORY_STYLE.get(cat, {"label": cat})["label"] for cat in category_keys],
            fontsize=_PARTIAL_INFO_FONT["tick"],
        )
        ax.set_ylabel(r"$R^2$", fontsize=_PARTIAL_INFO_FONT["axis_label"])
        ymax = max(
            categories[cat][metric_values[m]] for cat in category_keys for m in metric_keys
        )
        ax.set_ylim(0.0, min(1.12, ymax + 0.10))
        ax.set_xlim(-0.6, len(category_keys) - 0.4)
        ax.grid(True, axis="y", linestyle="-", linewidth=0.4, alpha=0.18, zorder=0)

        if title is not None:
            ax.set_title(title, fontsize=_PARTIAL_INFO_FONT["title"], pad=6)

        leg = ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=True,
            columnspacing=1.0,
            handlelength=1.2,
        )
        _style_partial_info_legend(leg)

        fig.subplots_adjust(left=0.16, right=0.98, top=0.78, bottom=0.16)
        _save_partial_info_figure(fig, save_dir, filename, show=(save_dir is None))


def _draw_r2_matrix_heatmap(
    r2_matrix,
    *,
    labels,
    title: str,
    save_dir: str | None,
    filename: str,
    figsize,
    vmin: float,
    vmax: float,
    cmap: str,
    outline_mask=None,
    outline_color: str | None = None,
):
    """Dot-by-dot R² heatmap with annotated cells and an optional cell outline.

    Negative R² is clipped to zero, both in the colours and the printed values;
    elements without a value (NaN) are left blank.
    """
    r2_mat = np.array(r2_matrix, dtype=float)
    r2_mat[r2_mat < 0.0] = 0.0
    n_dots = r2_mat.shape[0]

    with mpl.rc_context(_PARTIAL_INFO_RC):
        fig, ax = plt.subplots(figsize=figsize)
        _style_partial_info_axis(ax)

        display_mat = np.where(np.isfinite(r2_mat), r2_mat, np.nan)
        im = ax.imshow(display_mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")

        if outline_mask is not None:
            for i in range(n_dots):
                for j in range(n_dots):
                    if np.isfinite(r2_mat[i, j]) and outline_mask[i, j]:
                        ax.add_patch(plt.Rectangle(
                            (j - 0.5, i - 0.5), 1, 1,
                            fill=False,
                            edgecolor=outline_color,
                            linewidth=1.8,
                            zorder=4,
                        ))

        for i in range(n_dots):
            for j in range(n_dots):
                val = r2_mat[i, j]
                if not np.isfinite(val):
                    continue
                ax.text(
                    j, i, f"{val:.2f}",
                    ha="center", va="center",
                    fontsize=_PARTIAL_INFO_FONT["value"],
                    zorder=5,
                )

        ax.set_xticks(range(n_dots))
        ax.set_yticks(range(n_dots))
        ax.set_xticklabels(labels, fontsize=_PARTIAL_INFO_FONT["tick"])
        ax.set_yticklabels(labels, fontsize=_PARTIAL_INFO_FONT["tick"])
        ax.set_title(title, fontsize=_PARTIAL_INFO_FONT["title"], pad=6)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(r"$R^2$", fontsize=_PARTIAL_INFO_FONT["axis_label"])
        cbar.ax.tick_params(labelsize=_PARTIAL_INFO_FONT["tick"], width=0.8, length=3)
        cbar.outline.set_linewidth(0.6)

        fig.subplots_adjust(left=0.14, right=0.88, top=0.84, bottom=0.22)
        _save_partial_info_figure(fig, save_dir, filename, show=(save_dir is None))


def plot_r2_matrix_heatmap(
    r2_per_element,
    property_name: str,
    *,
    n_dots: int | None = None,
    save_dir: str | None = None,
    filename: str = "heatmap_r2_matrix_elements.pdf",
    figsize=(3.3, 2.8),
    title: str | None = None,
    vmin: float = 0.0,
    vmax: float = 1.0,
    cmap: str = "viridis",
    mark_non_neighbors: bool = True,
):
    """
    Per-element R² of a single run as a dot-by-dot matrix heatmap.

    Pairs with ``ev.evaluate_checkpoint``:

        out = ev.evaluate_checkpoint(run_dir)
        pu.plot_r2_matrix_heatmap(
            out["metrics"]["tc_meV"]["r2_per_element"], "tc_meV", n_dots=out["n_dots"],
        )

    Dot labels are grid coordinates and non-neighbor elements are outlined when
    the dots sit on a square grid; otherwise dots are labelled by index and no
    neighbor relation is drawn.
    """
    r2_per_element = np.asarray(r2_per_element, dtype=float).ravel()
    property_name = _normalize_property_name(property_name)
    if n_dots is None:
        n_dots = _infer_n_dots_from_predictions(property_name, len(r2_per_element))
    r2_matrix = _build_r2_matrix(r2_per_element, property_name, n_dots)

    try:
        labels = _dot_grid_labels(n_dots)
        outline_mask = _non_neighbor_mask(n_dots, property_name) if mark_non_neighbors else None
    except ValueError:
        labels = [str(i) for i in range(n_dots)]
        outline_mask = None

    _draw_r2_matrix_heatmap(
        r2_matrix,
        labels=labels,
        title=title if title is not None else f"{property_name}: per-element $R^2$",
        save_dir=save_dir,
        filename=filename,
        figsize=figsize,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        outline_mask=outline_mask,
        outline_color=_PARTIAL_INFO_METRIC_STYLE["non_neighbor"]["color"],
    )


def heatmap_matrix_elements_partial_information(
    data: dict,
    save_dir: str,
    filename: str = "heatmap_matrix_elements_partial_information.pdf",
    figsize=(3.3, 2.8),
    title: str | None = None,
    category_key: str = "partial",
    vmin: float = 0.0,
    vmax: float = 1.0,
    cmap: str = "viridis",
):
    """
    Heatmap of per-element R² for the partial-information (4-cut) condition only.

    Non-nearest-neighbor matrix elements are outlined in the same orange used
    for the non-nearest-neighbor bars in `bar_plot_partial_information`.
    """
    categories = data["categories"]
    if category_key not in categories:
        raise KeyError(
            f"Category {category_key!r} not found in data. Available: {list(categories.keys())}"
        )
    category = categories[category_key]
    n_dots = data["n_dots"]

    if title is None:
        title = f"MSE={category['mse']:.4f}, MAE={category['mae']:.4f}"

    _draw_r2_matrix_heatmap(
        category["r2_matrix"],
        labels=data.get("dot_labels", _dot_grid_labels(n_dots)),
        title=title,
        save_dir=save_dir,
        filename=filename,
        figsize=figsize,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        outline_mask=data["non_neighbor_mask"],
        outline_color=_PARTIAL_INFO_METRIC_STYLE["non_neighbor"]["color"],
    )


# ======================================================================================
# Cross-system paper figures (radar + per-element RMSE/MAE)
#
# Data loading / seed aggregation lives in ``src.utilities.eval``; these helpers only
# draw. Both consume the summary dict from ``ev.summarize_multiseed_systems``.
# ======================================================================================

_SYSTEM_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
_TASK_TEX = {"E_c": r"$E$", "alpha": r"$\alpha$", "tc_meV": r"$t_{\mathrm{c}}$"}
_TASK_COLORS = {"E_c": "#0072B2", "alpha": "#D55E00", "tc_meV": "#009E73"}
_TASK_BASE = {"E_c": "E", "alpha": r"\alpha", "tc_meV": "t"}
_CLASS_TEXT = {"diag": "diag.", "offdiag": "off-diag.", "nn": "n.n.", "nnn": "non-n.n."}
_R2_FLOOR = 0.5
_R2_CEIL = 0.9995


def r2_to_nines(r2):
    """-log10(1 - R^2). Equal visual steps for equal factor-10 error reductions."""
    r2 = np.asarray(r2, dtype=float)
    return -np.log10(np.clip(1.0 - r2, 1.0 - _R2_CEIL, None))


def _radial_ticks(rmin, rmax, radial):
    """Interior R^2 tick positions/labels for the radar radial axis."""
    span = rmax - rmin
    if span <= 0:
        return np.array([]), []

    if radial == "linear":
        for step in (0.2, 0.1, 0.05, 0.02, 0.01):
            lo = np.ceil((rmin + 0.02 * span) / step) * step
            hi = np.floor((rmax - 0.02 * span) / step) * step
            if hi < lo:
                continue
            ticks = np.arange(lo, hi + 0.5 * step, step)
            if 3 <= len(ticks) <= 7:
                return ticks, [f"{v:g}" for v in ticks]
        ticks = np.linspace(rmin + 0.08 * span, rmax - 0.08 * span, 5)
        return ticks, [f"{v:.2f}" for v in ticks]

    # nines: equal visual rings, label with corresponding R^2
    ticks = np.linspace(rmin + 0.08 * span, rmax - 0.08 * span, 5)
    r2 = 1.0 - np.power(10.0, -ticks)
    labels = [
        f"{v:.3f}" if v >= 0.99 else (f"{v:.2f}" if v >= 0.9 else f"{v:.1f}")
        for v in r2
    ]
    return ticks, labels


def radar_group_r2(
    summary,
    save_dir=None,
    filename="radar_group_r2.pdf",
    figsize=(3.9, 3.9),
    radial="linear",
    r2_floor=None,
    show_band=True,
    annotate_counts=True,
    title=None,
):
    """One radar, one polygon per system, element-group axes, seed band = min-max.

    Args:
        summary: from ``ev.summarize_multiseed_systems``.
        radial: ``'linear'`` (equal R^2 spacing) or ``'nines'`` (-log10(1-R^2)).
    """
    keys = summary["group_keys"]
    systems = summary["systems"]
    if not keys or not systems:
        raise ValueError("summary has no groups or no systems.")

    lows, highs = [], []
    for s in systems:
        for k in keys:
            g = systems[s]["groups"].get(k)
            if g and np.isfinite(g["min"]):
                lows.append(g["min"])
                highs.append(g["max"])
    if not lows:
        raise ValueError("No finite group R^2 values to plot.")

    if radial == "nines":
        fwd, r_hard_min = r2_to_nines, 0.0
    elif radial == "linear":
        fwd, r_hard_min = (lambda v: np.asarray(v, dtype=float)), 0.0
    else:
        raise ValueError("radial must be 'nines' or 'linear'")

    # Margins in transformed space; padding in R^2 overshoots 1 and collapses the plot.
    r_lo, r_hi = float(fwd(min(lows))), float(fwd(max(highs)))
    span = max(r_hi - r_lo, 1e-6)
    rmin = r_lo - 0.18 * span if r2_floor is None else float(fwd(r2_floor))
    rmax = min(r_hi + 0.12 * span, float(fwd(_R2_CEIL)) if radial == "nines" else 1.0)
    rmin = max(rmin, r_hard_min)

    rticks, rlabels = _radial_ticks(rmin, rmax, radial)
    theta = np.linspace(0, 2 * np.pi, len(keys), endpoint=False)

    with mpl.rc_context(_PARTIAL_INFO_RC):
        fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection="polar"))
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)

        for n, (label, sysres) in enumerate(systems.items()):
            color = _SYSTEM_COLORS[n % len(_SYSTEM_COLORS)]
            g = sysres["groups"]
            mean = np.array([g[k]["mean"] if k in g else np.nan for k in keys])
            lo = np.array([g[k]["min"] if k in g else np.nan for k in keys])
            hi = np.array([g[k]["max"] if k in g else np.nan for k in keys])
            ok = np.isfinite(mean)
            th = np.concatenate([theta[ok], theta[ok][:1] + 2 * np.pi])
            raw_r = fwd(mean[ok])
            rr = np.clip(raw_r, rmin, rmax)
            below = raw_r < rmin
            if below.any():
                ax.plot(
                    theta[ok][below], np.full(below.sum(), rmin),
                    marker="v", ms=5, ls="none", color=color,
                    mec="0.15", mew=0.6, zorder=6,
                )
            rr = np.concatenate([rr, rr[:1]])
            ax.plot(
                th, rr, color=color, lw=1.4, marker="o", ms=3.6,
                mfc="white", mew=1.1, label=label, zorder=4,
            )
            ax.fill(th, rr, color=color, alpha=0.08, lw=0, zorder=2)
            if show_band and len(sysres["seeds"]) > 1:
                blo = np.clip(fwd(lo[ok]), rmin, rmax)
                bhi = np.clip(fwd(hi[ok]), rmin, rmax)
                ax.fill_between(
                    th, np.concatenate([blo, blo[:1]]),
                    np.concatenate([bhi, bhi[:1]]),
                    color=color, alpha=0.20, lw=0, zorder=3,
                )

        step = 2 * np.pi / len(keys)
        starts = [n for n, k in enumerate(keys) if n == 0 or k[0] != keys[n - 1][0]]
        for b in starts:
            ax.plot(
                [theta[b] - step / 2] * 2, [rmin, rmax],
                color="0.55", lw=0.7, ls=":", zorder=1,
            )

        xlabels = []
        for k in keys:
            lab = summary["group_labels"][k]
            counts = {
                systems[s]["groups"][k]["n_elements"]
                for s in systems if k in systems[s]["groups"]
            }
            if annotate_counts and len(counts) == 1:
                n_el = counts.pop()
                lab += f"\n{n_el} element" + ("s" if n_el > 1 else "")
            xlabels.append(lab)

        if len(rticks):
            ax.set_rgrids(rticks, labels=rlabels, fontsize=6, angle=90.0)
        ax.set_rlim(rmin, rmax)
        ax.set_xticks(theta)
        ax.set_xticklabels(xlabels, fontsize=7)
        ax.tick_params(axis="x", pad=6)
        for lab, k in zip(ax.get_xticklabels(), keys):
            lab.set_color(_TASK_COLORS[k[0]])
        ax.grid(color="0.75", lw=0.5)
        ax.spines["polar"].set_linewidth(0.8)
        ax.set_title(
            title or r"test $R^2$ (mean over seeds, band = seed min-max)",
            fontsize=8, pad=24,
        )
        leg = ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.09),
            ncol=2, columnspacing=1.0, handlelength=1.4,
        )
        _style_partial_info_legend(leg)
        _save_partial_info_figure(fig, save_dir, filename, show=(save_dir is None))
        return fig


def dotplot_element_errors(
    summary,
    save_dir=None,
    filename="element_errors.pdf",
    figsize=(7.1, 3.2),
    metrics=("rmse", "mae"),
    title=None,
    ylim=None,
):
    """Per-element RMSE (open square) and MAE (filled circle), all systems in one panel.

    RMSE shares a linear axis with MAE; the gap between them is an outlier diagnostic
    (≈1.25 for Gaussian residuals). Error bars are seed min-max.
    """
    systems = summary["systems"]
    tasks = summary["tasks"]
    class_order = ("diag", "offdiag", "nn", "nnn")
    marker = {"rmse": "s", "mae": "o"}
    filled = {"rmse": False, "mae": True}

    meta = {}
    for sysres in systems.values():
        for key, rec in sysres["elements"].items():
            meta.setdefault(key, rec["cls"])
    keys = sorted(
        meta,
        key=lambda k: (tasks.index(k[0]), class_order.index(meta[k]), k[1], k[2]),
    )
    xpos = {k: n for n, k in enumerate(keys)}
    n_sys = len(systems)
    jitter = np.linspace(-0.26, 0.26, n_sys) if n_sys > 1 else np.array([0.0])

    blocks, cur, start = [], None, 0
    for n, k in enumerate(keys):
        tag = (k[0], meta[k])
        if tag != cur:
            if cur is not None:
                blocks.append((cur, start, n - 1))
            cur, start = tag, n
    blocks.append((cur, start, len(keys) - 1))

    with mpl.rc_context(_PARTIAL_INFO_RC):
        fig, ax = plt.subplots(figsize=figsize)
        _style_partial_info_axis(ax)

        for bi, ((task, cls), a, b) in enumerate(blocks):
            if bi % 2 == 0:
                ax.axvspan(a - 0.5, b + 0.5, color="0.93", lw=0, zorder=0)
            if a > 0 and task != keys[a - 1][0]:
                ax.axvline(a - 0.5, color="0.4", lw=0.8, zorder=1)

        for n, (label, sysres) in enumerate(systems.items()):
            color = _SYSTEM_COLORS[n % len(_SYSTEM_COLORS)]
            for metric in metrics:
                xs, ys, lo, hi = [], [], [], []
                for k, rec in sysres["elements"].items():
                    m = rec[metric]
                    xs.append(xpos[k] + jitter[n])
                    ys.append(m["mean"])
                    lo.append(m["mean"] - m["min"])
                    hi.append(m["max"] - m["mean"])
                ax.errorbar(
                    xs, ys, yerr=[lo, hi], fmt=marker[metric], ms=3.4, lw=0,
                    elinewidth=0.8, capsize=1.4, capthick=0.8, color=color,
                    ecolor=color, zorder=3,
                    mfc=color if filled[metric] else "white",
                    mec=color, mew=1.0,
                )
            if set(metrics) == {"rmse", "mae"}:
                for k, rec in sysres["elements"].items():
                    ax.plot(
                        [xpos[k] + jitter[n]] * 2,
                        [rec["mae"]["mean"], rec["rmse"]["mean"]],
                        color=color, lw=0.7, alpha=0.55, zorder=2,
                    )

        ymax = max(
            r[m]["max"]
            for s in systems.values()
            for r in s["elements"].values()
            for m in metrics
        )
        ax.set_ylim(*(ylim or (0.0, ymax * 1.14)))
        top = ax.get_ylim()[1]
        for (task, cls), a, b in blocks:
            ax.text(
                (a + b) / 2, top - 0.012 * top, _CLASS_TEXT.get(cls, cls),
                ha="center", va="top", fontsize=6, color="0.35", zorder=5,
            )
        for task in tasks:
            idx = [xpos[k] for k in keys if k[0] == task]
            if idx:
                ax.text(
                    np.mean(idx), 0.02 * top, _TASK_TEX[task],
                    ha="center", va="bottom", fontsize=10,
                    color=_TASK_COLORS[task], zorder=5,
                )

        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(
            [rf"${_TASK_BASE[k[0]]}_{{{k[1]}{k[2]}}}$" for k in keys],
            fontsize=6, rotation=90,
        )
        ax.set_xlim(-0.7, len(keys) - 0.3)
        ax.set_ylabel("error (robust-scaled target units)")
        ax.grid(axis="y", lw=0.4, alpha=0.25, zorder=1)
        if title:
            ax.set_title(title, fontsize=9, pad=4)

        handles = [
            Line2D([0], [0], marker="o", color="0.25", lw=0, ms=4, label="MAE"),
            Line2D(
                [0], [0], marker="s", color="0.25", lw=0, ms=4,
                mfc="white", mew=1.0, label="RMSE",
            ),
        ]
        handles += [
            Line2D(
                [0], [0], marker="o", lw=0, ms=4,
                color=_SYSTEM_COLORS[n % len(_SYSTEM_COLORS)], label=label,
            )
            for n, label in enumerate(systems)
        ]
        leg = ax.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
            ncol=len(handles), handlelength=1.2, columnspacing=1.0, fontsize=6.5,
        )
        _style_partial_info_legend(leg)
        fig.tight_layout()
        _save_partial_info_figure(fig, save_dir, filename, show=(save_dir is None))
        return fig


# ---------------------------------------------------------------------------
# Full-input vs mask-trained model (output of csd_reconstruction.compare_full_vs_masked)
# ---------------------------------------------------------------------------

_FVM_BLUE, _FVM_ORANGE = "#2a78d6", "#eb6834"
_FVM_INK, _FVM_INK2, _FVM_MUTED, _FVM_GRID, _FVM_AXIS = (
    "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7",
)
_FVM_TASKS = ("E_c", "alpha", "tc_meV")
_FVM_TASK_TEX = {"E_c": r"$E_c$", "alpha": r"$\alpha$", "tc_meV": r"$t_c$"}
_FVM_CUTS = ("c–v", "c–h", "v–h")
_FVM_RC = {
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "serif",
    "mathtext.fontset": "cm", "axes.edgecolor": _FVM_AXIS, "axes.labelcolor": _FVM_INK,
    "xtick.color": _FVM_INK2, "ytick.color": _FVM_INK2, "axes.grid": False,
    "grid.color": _FVM_GRID, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
}


def _fvm_r2(gt: np.ndarray, pred: np.ndarray, task: str, multioutput: str,
            n_boot: int = 1000) -> tuple[float, float]:
    """sklearn R² over the test set on the predicted entries of (N, n, n) matrices,
    and its bootstrap standard error over test samples."""
    n = gt.shape[1]
    if task == "alpha":
        idx = [(i, j) for i in range(n) for j in range(n)]
    else:
        k = 1 if task == "tc_meV" else 0
        idx = [(i, j) for i in range(n) for j in range(i + k, n)]
    ys = np.column_stack([gt[:, i, j] for i, j in idx])
    ps = np.column_stack([pred[:, i, j] for i, j in idx])
    rng = np.random.default_rng(0)
    boots = [r2_score(ys[b], ps[b], multioutput=multioutput)
             for b in rng.integers(0, len(ys), size=(n_boot, len(ys)))]
    return float(r2_score(ys, ps, multioutput=multioutput)), float(np.std(boots, ddof=1))


def _fvm_sample_mean(per_cut) -> np.ndarray:
    """(N, n_cuts) -> (N,) mean over cuts, keeping NaN/inf out of the average."""
    x = np.asarray(per_cut, float)
    out = np.full(x.shape[0], np.nan)
    for i, row in enumerate(x):
        finite = row[np.isfinite(row)]
        if finite.size:
            out[i] = finite.mean()
    return out


def _fvm_mask_step(mask_cfg) -> int | None:
    """Points-mask stride from the stored cfg (JSON string or dict), else None."""
    if isinstance(mask_cfg, np.ndarray):
        mask_cfg = mask_cfg.item()
    if isinstance(mask_cfg, (bytes, np.bytes_)):
        mask_cfg = mask_cfg.decode()
    if isinstance(mask_cfg, str):
        try:
            mask_cfg = json.loads(mask_cfg)
        except json.JSONDecodeError:
            return None
    if not isinstance(mask_cfg, dict) or str(mask_cfg.get("type", "")).lower() != "points":
        return None
    nth = mask_cfg.get("nth", mask_cfg.get("reduce_factor"))
    return int(nth) if nth is not None else None


def _fvm_masked_display(mk: np.ndarray, step: int | None):
    """Upsample a points lattice; drawn antialiased, every dot keeps the same size."""
    if step is None:
        return mk
    if not (np.isfinite(mk[::step, ::step]).any() and np.nanstd(mk[::step, ::step]) > 0):
        return mk
    shown = np.full_like(mk, np.nan)
    shown[::step, ::step] = mk[::step, ::step]
    return np.ma.masked_invalid(np.kron(shown, np.ones((16, 16))))


def _fvm_spacing_err(E_pred, a_pred, E_gt, a_gt) -> np.ndarray:
    """(N,) mean relative error of the diamond spacings E_ii / alpha_ii."""
    sp = lambda E, a: np.diagonal(E, axis1=1, axis2=2) / np.diagonal(a, axis1=1, axis2=2)
    return np.abs(sp(E_pred, a_pred) / sp(E_gt, a_gt) - 1).mean(axis=1)


def _fvm_hist(ax, full, masked, *, bins, xlabel, xlim=None, ylabel=None):
    """Overlapping step-filled histograms with mean markers."""
    for vals, color in ((full, _FVM_BLUE), (masked, _FVM_ORANGE)):
        ax.hist(vals, bins=bins, density=True, histtype="stepfilled",
                color=color, alpha=0.28, lw=0, zorder=2)
        ax.hist(vals, bins=bins, density=True, histtype="step",
                color=color, lw=1.15, zorder=3)
        ax.axvline(float(np.mean(vals)), color=color, ls="--", lw=0.9, alpha=0.95, zorder=4)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(axis="y", color=_FVM_GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5)


def plot_full_vs_masked(
    result,
    *,
    r2_kind: str = "uniform",
    distance: str = "hausdorff",
    save_path: str | list[str] | None = None,
    show: bool = True,
):
    """Example panel + R² bars + SSIM / edge-distance histograms + edge distance
    vs diamond-spacing error, full vs masked.

    Parameters
    ----------
    result :
        Dict returned by ``csd_reconstruction.compare_full_vs_masked`` or the
        path of the ``.npz`` it saved.
    r2_kind :
        sklearn ``r2_score`` over the whole test set, as in ``evaluate_checkpoint``:
        ``"uniform"`` (per-element average, its default) or ``"pooled"``
        (``variance_weighted``).
    distance :
        Edge-distance histogram: ``"hausdorff"``, ``"hd95"`` or ``"assd"``.
    save_path :
        File path(s) to write (e.g. ``["fig.pdf", "fig.png"]``).
    """
    if isinstance(result, (str, os.PathLike)):
        with np.load(result, allow_pickle=True) as z:
            result = {k: z[k] for k in z.files}
    d = result
    multioutput = {"uniform": "uniform_average", "pooled": "variance_weighted"}[r2_kind]
    dist_label = {"hausdorff": "Hausdorff (px)", "hd95": "HD95 (px)", "assd": "ASSD (px)"}[distance]

    with mpl.rc_context(_FVM_RC):
        fig = plt.figure(figsize=(3.375, 8.75))
        outer = fig.add_gridspec(4, 1, height_ratios=[3.9, 1.05, 1.15, 1.3], hspace=0.44)
        gs_img = outer[0].subgridspec(3, 3, hspace=0.06, wspace=0.04)
        gs_hist = outer[2].subgridspec(1, 2, wspace=0.28)

        # --- example panel -------------------------------------------------------
        gt, mk = np.asarray(d["panel_gt"]), np.asarray(d["panel_masked"])
        resim = u.prepare_model_images(
            np.asarray(d["panel_resim_raw"])[None], img_size=gt.shape[-2:],
        ).numpy()[:, 0]
        step = _fvm_mask_step(d.get("mask_cfg"))
        mid_title = f"masked input ({100 / step**2:.0f}%)" if step else "model input"
        titles = ("ground truth", mid_title, "re-simulated")
        lo, hi = float(np.nanmin(gt)), float(np.nanmax(gt))
        cmap = plt.get_cmap("gray").copy()
        cmap.set_bad("black")
        for r in range(gt.shape[0]):
            for c, img in enumerate((gt[r], _fvm_masked_display(mk[r], step), resim[r])):
                ax = fig.add_subplot(gs_img[r, c])
                ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi,
                          interpolation="antialiased" if c == 1 and step else "nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title(titles[c], fontsize=7, pad=3, color=_FVM_INK)
                if c == 0 and r < len(_FVM_CUTS):
                    ax.set_ylabel(_FVM_CUTS[r], fontsize=7, color=_FVM_INK2)

        # --- test-set R² ------------------------------------------------------------
        ax = fig.add_subplot(outer[1])
        x = np.arange(len(_FVM_TASKS))
        w = 0.34
        r2, r2_se = {}, {}
        for tag in ("full", "masked"):
            r2[tag], r2_se[tag] = map(np.array, zip(*[
                _fvm_r2(np.asarray(d[f"gt_{t}"]), np.asarray(d[f"{tag}_{t}"]), t, multioutput)
                for t in _FVM_TASKS]))
        err_kw = dict(elinewidth=0.8, capthick=0.8, ecolor=_FVM_INK, zorder=3)
        for tag, dx, color in (("full", -w / 2, _FVM_BLUE), ("masked", w / 2, _FVM_ORANGE)):
            ax.bar(x + dx, r2[tag], w, yerr=r2_se[tag], color=color, zorder=2,
                   capsize=2.0, error_kw=err_kw)
            for xi, mi, ei in zip(x, r2[tag], r2_se[tag]):
                ax.text(xi + dx, mi + ei + 0.008, f"{mi:.3f}", ha="center",
                        va="bottom", fontsize=5.5, linespacing=0.95, color=_FVM_INK2)
        lowest = float(np.nanmin(np.concatenate([r2[t] - r2_se[t] for t in r2])))
        y_lo = min(max(0.0, lowest - 0.04), 0.85)
        ax.set_ylim(y_lo, 1.0 + 0.25 * (1.0 - y_lo))
        ax.set_yticks([t for t in ax.get_yticks() if y_lo <= t <= 1.0])
        ax.set_xticks(x, [_FVM_TASK_TEX[t] for t in _FVM_TASKS])
        ax.set_ylabel(rf"$R^2$")
        ax.set_xlim(-0.55, len(_FVM_TASKS) - 0.45)
        ax.axhline(1.0, color=_FVM_AXIS, lw=0.5, ls=":", zorder=1)
        ax.grid(axis="y", color=_FVM_GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5)
        ax.legend(
            handles=[
                Patch(facecolor=_FVM_BLUE, edgecolor=_FVM_BLUE, label="full input", alpha=0.85),
                Patch(facecolor=_FVM_ORANGE, edgecolor=_FVM_ORANGE, label="masked", alpha=0.85),
            ],
            loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.02),
            handlelength=1.3, columnspacing=1.4, fontsize=6.5, frameon=False,
        )

        # --- SSIM / edge-distance histograms ---------------------------------------
        def finite(key):
            v = _fvm_sample_mean(d[key])
            return v[np.isfinite(v)]

        sf, sm = finite("ssim_full"), finite("ssim_masked")
        hf, hm = finite(f"{distance}_full"), finite(f"{distance}_masked")
        ax_s = fig.add_subplot(gs_hist[0, 0])
        ax_h = fig.add_subplot(gs_hist[0, 1])
        s_lo = max(0.0, min(sf.min() if sf.size else 0.7, sm.min() if sm.size else 0.7) - 0.02)
        _fvm_hist(ax_s, sf, sm, bins=np.linspace(s_lo, 1.0, 18), xlabel="SSIM",
                  xlim=(s_lo, 1.0), ylabel="density")
        h_hi = max(hf.max() if hf.size else 1.0, hm.max() if hm.size else 1.0)
        _fvm_hist(ax_h, hf, hm, bins=np.linspace(0.0, h_hi, 18), xlabel=dist_label,
                  xlim=(0.0, h_hi))
        for a, full, msk, fmt in ((ax_s, sf, sm, "{:.3f}"), (ax_h, hf, hm, "{:.1f}")):
            for y, vals, color, label in ((1.17, full, _FVM_BLUE, "full"),
                                          (1.04, msk, _FVM_ORANGE, "mask")):
                se = np.std(vals, ddof=1) / np.sqrt(vals.size)
                a.text(0.5, y, f"{label} {fmt.format(np.mean(vals))} ± {fmt.format(se)}",
                       transform=a.transAxes, ha="center", va="bottom",
                       fontsize=6.5, fontweight="bold", color=color)
        ax_s.legend(
            handles=[Line2D([0], [0], color=_FVM_MUTED, ls="--", lw=0.9, label="mean")],
            loc="upper left", fontsize=5.5, handlelength=1.4, frameon=False,
        )

        # --- edge distance vs diamond-spacing error -----------------------------------
        ax = fig.add_subplot(outer[3])
        for tag, color, label in (("full", _FVM_BLUE, "full"), ("masked", _FVM_ORANGE, "mask")):
            err = 100 * _fvm_spacing_err(d[f"{tag}_E_c"], d[f"{tag}_alpha"],
                                         d["gt_E_c"], d["gt_alpha"])
            dist = _fvm_sample_mean(d[f"{distance}_{tag}"])
            ok = np.isfinite(dist) & (err > 0)
            rho = spearmanr(err[ok], dist[ok])[0]
            ax.scatter(err[ok], dist[ok], s=6, color=color, alpha=0.45, lw=0, zorder=2,
                       label=rf"{label} ($\rho$={rho:.2f})")
            ax.scatter(np.median(err[ok]), np.median(dist[ok]), s=40, marker="D",
                       color=color, edgecolor=_FVM_INK, lw=0.7, zorder=4)
        ax.set_xscale("log")
        ax.set_xlabel(r"diamond-spacing error $|\Delta(E_{ii}/\alpha_{ii})|$ (%)")
        ax.set_ylabel(dist_label)
        ax.grid(color=_FVM_GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5)
        ax.legend(loc="upper left", fontsize=5.5, handletextpad=0.2, markerscale=1.5,
                  title="◆ median", title_fontsize=5.5)

        for path in ([save_path] if isinstance(save_path, str) else save_path or []):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            fig.savefig(path, dpi=800)
            print("wrote", path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig