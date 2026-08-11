import os
import re
import numbers
import numpy as np
import torch
from typing import Mapping, Sequence, Optional, Union, Dict, Any
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from mechanistic_avalanche.models.vit_classifier import remap_head_indices
# Local import fallback for optional dependencies when plotting in isolation
try:
    import tqdm  # noqa: F401
except Exception:
    tqdm = None


def extract_classifier_weight(
    model_state: Dict[str, Any],
    task_id: int,
    device: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """
    Extract classifier head weights for a specific task from a model state dict.
    
    Args:
        model_state: Model state dictionary (will be remapped if needed)
        task_id: Task index to extract weights for
        device: Optional device to move tensor to
        
    Returns:
        Classifier weight tensor for the task, or None if not found
    """
    model_state = remap_head_indices(model_state)
    
    for key, value in model_state.items():
        if f'heads.{task_id}.weight' in key or "classifier.weight" in key:
            if device is not None:
                return value.to(device)
            return value
    
    return None


# Mapping of internal metric names to user-friendly display names
METRIC_DISPLAY_NAMES = {
    'capacities_norm': 'overlap',
    'betas': 'Feat. Contribution',
    'gammas': 'alignment',
    'capacities': 'capacity',
    'capacity_gamma': 'alignment-weighted capacity',
    'norms': 'feature norm',
    'capacity_inter': 'inter-task capacity',
    'capacity_norm_inter': 'inter-task norm capacity',
    'capacity_readout': 'readout-weighted capacity',
    'arrangement_distortion': 'arrangement distortion',
    "capacities norm": "Norm. Capacity",
    "capacities_norm": "Norm. Capacity",
    "capacity norm": "Norm. Capacity",
    "capacity_norm": "Norm. Capacity",
    "accuracy": "Accuracy",
    "mse": "MSE",
}


def plot_task_metrics(
    mean: Mapping[Union[int, str], Sequence[Union[float, np.floating]]],
    std: Optional[Mapping[Union[int, str], Union[
        Sequence[Union[float, np.floating]], float, np.floating
    ]]] = None,
    metric: str = 'metric',
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    show_stage_vlines: bool = True,
    marker_every: int = 1,
    figsize: tuple = (6, 3),
    start_at_zero: bool = False,
    save_dir: Optional[str] = None,
    output_format: str = "png",  
    show_legend=True,
    legend_only=False,
    palette: Optional[Union[str, Sequence[str]]] = None,
):
    """
    Plot capacity trajectories for each task, with optional std error bars.

    Parameters
    ----------
    mean
        Mapping like defaultdict(list) where each key is a task id (e.g., 0..T-1)
        and each value is a list/sequence of mean over training stages,
        including stage 0 (initial). Lists can be of different lengths.
    std
        Optional mapping with the same keys as `mean`. Each value can be:
        - a sequence of std values (any length; will be aligned/truncated), or
        - a single scalar to be broadcast to that task's length.
        If None, only the mean lines are plotted.
    title, subtitle, ylabel, xlabel
        Texts for the plot.
    show_stage_vlines
        If True, draw faint dashed vertical lines at integer stages.
    marker_every
        Place a marker every N points on each line (use None/0 for no markers).
    figsize
        Matplotlib figure size.
    output_format
        File format for saving the figure ("png" or "pdf"). Default is "png".
    capsize
        Length of the error bar caps (passed to matplotlib.errorbar).
    palette
        Optional; can be:
        - None (default): use the original hard-coded color list;
        - a matplotlib colormap name (str), e.g. 'tab10', 'viridis', etc.;
        - an iterable/list of color specifications to be used as the cycle.
    """   
    display_name = METRIC_DISPLAY_NAMES.get(metric, metric).replace('_', ' ').title()

    if title is None:
        title = f"{display_name} Evolution by Task Features"
        
    if xlabel is None:
        xlabel = f"Training Stage (0=Initial, 1=After Task 1, etc.)"
    
    if ylabel is None:
        ylabel = f"{display_name} of Task Features"
    else:
        ylabel = display_name.title()

    # Sort tasks: numbers first (by value), then strings (try to extract number if possible)
    def sort_key(x):
        if isinstance(x, int):
            return (1, x)
        elif isinstance(x, str):
            # Special case: "x=" or similar (no number after '=')
            if re.match(r'.*=\s*$', x):
                return (0, x)
            # Try to extract a number from the string
            match = re.search(r'\d+', x)
            if match:
                return (2, int(match.group()))
            else:
                return (3, x)
        else:
            return (4, x)
    try:
        tasks = sorted(mean.keys(), key=sort_key)
    except TypeError:
        tasks = list(mean.keys())

    # Determine the max number of stages among tasks
    max_len = max(len(v) for v in mean.values())
    
    x = np.arange(max_len)
    
    if not start_at_zero:
        x += 1 # stages start at 1 on the x-axis

    # Time points (0 = initial, then after each task)
    time_points = list(x)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_anchor('E')

    # Colors to cycle through per task. Default palette preserved for backward compatibility.
    default_colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    if palette is None:
        colors = default_colors
    elif isinstance(palette, str):
        try:
            cmap = plt.get_cmap(palette)
            n = max(len(tasks), 1)
            colors = [cmap(i / (n - 1) if n > 1 else 0) for i in range(n)]
        except Exception:
            colors = default_colors
    else:
        # assume iterable of color specifications
        colors = list(palette)

    def _prepare_std_for_task(tkey, n_points):
        """Return an array of std for task `tkey` with length `n_points`, or None."""
        if std is None:
            return None
        if tkey not in std or std[tkey] is None:
            return None
        val = std[tkey]
        # Scalar -> broadcast
        if isinstance(val, numbers.Number):
            return np.ones(n_points, dtype=float) * float(val)
        # Sequence -> align/truncate to n_points
        try:
            arr = np.asarray([float(x) for x in val], dtype=float)
        except TypeError:
            # val was not iterable; coerce to single float
            arr = np.asarray([float(val)], dtype=float)
        if arr.size == 0:
            return None
        # Use the available portion
        return arr[:n_points]

    for t in tasks:
        y = np.asarray(list(map(float, mean[t])), dtype=float)
        this_x = np.asarray(time_points)[: len(y)]
        # determine an integer index for the task to pick a color and mark introduction
        try:
            task_index = int(t)
        except Exception:
            task_index = tasks.index(t)
        color = colors[task_index % len(colors)]
        
        if type(t) == int:
            label = f"Task {task_index+1}"
        else:
            if "=" in str(t):
                label = str(t).split("=")[-1]
                label = "-1" if not label else label
            else:
                label = str(t)

        # Styling for both line and shaded area (match reference)
        marker = 'o'
        linestyle = '-'
        linewidth = 2.0
        markersize = 6

        yerr = _prepare_std_for_task(t, len(y))
        if yerr is not None:
            # If yerr shorter than y, truncate y and x as well to match lengths
            m = min(len(y), len(yerr))
            this_x_plot = this_x[:m]
            y_plot = y[:m]
            yerr_plot = np.asarray(yerr[:m], dtype=float)

            # Plot line with markers
            ax.plot(this_x_plot, y_plot, marker + linestyle, color=color,
                    linewidth=linewidth, markersize=markersize,
                    markevery=marker_every if marker_every and marker_every > 0 else None,
                    label=label)

            # Fill between (y - std, y + std)
            ax.fill_between(this_x_plot, y_plot - yerr_plot, y_plot + yerr_plot,
                            color=color, alpha=0.2)
        else:
            ax.plot(this_x, y, marker + linestyle, color=color,
                    linewidth=linewidth, markersize=markersize,
                    markevery=marker_every if marker_every and marker_every > 0 else None,
                    label=label)

        # Mark when this task was introduced (vertical line at stage = task_index + 1)
        if show_stage_vlines and task_index < max_len:
            ax.axvline(x=task_index + 1, color=color, linestyle='--', alpha=0.5, linewidth=1)

    # Labels & titles

    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y: .2f}"))

    ax.grid(True, alpha=0.25)
    ax.set_position((0.1, 0.1, 0.78, 0.75))
    ax.margins(0)
    
    if show_legend:
        legend = ax.legend(title=None, bbox_to_anchor=(1.02, 0.5), loc="center left")
    else:
        legend = None
    
    fig.tight_layout(pad=0)
    fig.subplots_adjust(left=0.20, right=0.95, top=0.9, bottom=0.15)
    
    if save_dir is not None and not legend_only:
        os.makedirs(save_dir, exist_ok=True)
        # Use mapped name for filename if available, with underscores instead of spaces
        file_metric_name = METRIC_DISPLAY_NAMES.get(metric, metric).replace(' ', '_')
        filename = f"{file_metric_name}_evolution_by_task_{palette}.{output_format}"
        filepath = os.path.join(save_dir, filename)
        fig.savefig(filepath, dpi=300, bbox_inches="tight", bbox_extra_artists=(ax.yaxis.label,))
        
    if save_dir is not None and legend_only and legend is not None:
        # save a separate standalone legend figure
        os.makedirs(save_dir, exist_ok=True)
        handles, labels = ax.get_legend_handles_labels()
        leg_fig = plt.figure(figsize=(figsize[0], 0.1))
        leg_fig.legend(
            handles, 
            labels, 
            loc='center', 
            ncol=8,
            labelspacing=0.5,
            handlelength=1.0,
            handletextpad=0.5,
            columnspacing=1.2, 
            )
        filepath = os.path.join(save_dir, f"legend_{palette}.{output_format}")
        leg_fig.savefig(filepath, bbox_inches='tight')
        plt.close(leg_fig)
    
    return ax
