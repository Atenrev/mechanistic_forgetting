"""Visualization utilities for continual learning experiments.

This module provides functions for plotting results and saving
experiment outputs.
"""

import csv
import os
from typing import Any, Dict, List, Mapping, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_theoretical_vs_empirical(results_by_seed: Dict[int, Any], save_dir: str) -> None:
    """Plot theoretical bounds vs empirical loss changes.

    Creates three subplots:
        1. Exact theoretical prediction vs empirical loss change
        2. Upper bound vs empirical (should be above the line)
        3. Bound tightness over snapshots

    Args:
        results_by_seed: Dictionary mapping seed to experiment results
        save_dir: Directory to save the plot
    """
    # Aggregate keys across seeds
    all_keys = set()
    for res in results_by_seed.values():
        all_keys.update(res.get('theoretical_bounds', {}).keys())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for key in sorted(all_keys):
        empirical_vals = []
        exact_vals = []
        bound_vals = []

        for res in results_by_seed.values():
            if key in res.get('empirical_loss_change', {}):
                empirical_vals.extend(res['empirical_loss_change'][key])
                exact_vals.extend(res['theoretical_bounds'][key]['exact'])
                bound_vals.extend(res['theoretical_bounds'][key]['bound'])

        if not empirical_vals:
            continue

        # Plot 1: Exact theoretical vs empirical
        axes[0].scatter(exact_vals, empirical_vals, alpha=0.6, label=key)

        # Plot 2: Bound vs empirical
        axes[1].scatter(bound_vals, empirical_vals, alpha=0.6, label=key)

        # Plot 3: Relative tightness
        tightness = [e / b if b > 1e-10 else 0 for e, b in zip(empirical_vals, bound_vals)]
        axes[2].scatter(range(len(tightness)), tightness, alpha=0.6, label=key)

    # Configure plots
    if exact_vals:
        max_val = max(exact_vals) if exact_vals else 1
        axes[0].plot([0, max_val], [0, max_val], 'k--', alpha=0.3, label='y=x')
    axes[0].set_xlabel('Theoretical Exact ΔL (Eq. 9)')
    axes[0].set_ylabel('Empirical ΔL')
    axes[0].set_title('Exact Prediction vs Reality')
    axes[0].legend(fontsize=6)

    if bound_vals:
        max_val = max(bound_vals) if bound_vals else 1
        axes[1].plot([0, max_val], [0, max_val], 'k--', alpha=0.3)
    axes[1].set_xlabel('Theoretical Bound (Eq. 10)')
    axes[1].set_ylabel('Empirical ΔL')
    axes[1].set_title('Bound vs Reality\n(points should be below line)')
    axes[1].legend(fontsize=6)

    axes[2].axhline(y=1.0, color='r', linestyle='--', alpha=0.3, label='bound tightness=1')
    axes[2].set_xlabel('Snapshot index')
    axes[2].set_ylabel('Empirical / Bound')
    axes[2].set_title('Bound Tightness\n(<1 = bound holds)')
    axes[2].legend(fontsize=6)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'theoretical_validation.png'), dpi=150)
    plt.close()


def save_metrics_csv(
    results_by_seed: Dict[int, Any],
    metrics: List[str],
    save_dir: str,
    filename: str = "metrics_all.csv"
) -> None:
    """Save aggregated metrics to a CSV file.

    Args:
        results_by_seed: Dictionary mapping seed to experiment results
        metrics: List of metric names to save
        save_dir: Directory to save the CSV
        filename: Name of the CSV file
    """
    rows = []

    for metric in metrics:
        mean_map, std_map = aggregate_metric_across_seeds(results_by_seed, metric)
        if not mean_map:
            continue

        for training_exp, values in mean_map.items():
            for eval_exp, value in enumerate(values):
                std_value = std_map.get(training_exp, [])[eval_exp] if (
                    training_exp in std_map and eval_exp < len(std_map[training_exp])
                ) else 0.0
                rows.append([metric, training_exp + 1, eval_exp, value, std_value])

    if rows:
        csv_path = os.path.join(save_dir, filename)
        with open(csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['metric_name', 'training_exp', 'eval_exp', 'mean_value', 'std_value'])
            writer.writerows(rows)


def save_joint_metrics_csv(
    results_by_seed: Dict[int, Any],
    save_dir: str,
    filename: str = "joint_metrics.csv"
) -> None:
    """Save aggregated joint training metrics to a CSV file.

    Args:
        results_by_seed: Dictionary mapping seed to experiment results
        save_dir: Directory to save the CSV
        filename: Name of the CSV file
    """
    seeds = list(results_by_seed.keys())
    if not seeds or 'joint' not in results_by_seed[seeds[0]]:
        return

    n_tasks = len(results_by_seed[seeds[0]]['joint']['test_loss'])
    
    rows = []
    # Automatically handle all metrics present in the 'joint' results
    metric_names = list(results_by_seed[seeds[0]]['joint'].keys())
    
    for metric_name in metric_names:
        all_vals = []
        for seed in seeds:
            if 'joint' in results_by_seed[seed] and metric_name in results_by_seed[seed]['joint']:
                all_vals.append(results_by_seed[seed]['joint'][metric_name])
        
        if not all_vals:
            continue
            
        all_vals = np.array(all_vals) # (n_seeds, n_tasks)
        means = np.mean(all_vals, axis=0)
        stds = np.std(all_vals, axis=0)
        
        for task_idx in range(n_tasks):
            rows.append([metric_name, task_idx, float(means[task_idx]), float(stds[task_idx])])

    if rows:
        csv_path = os.path.join(save_dir, filename)
        with open(csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['metric_name', 'task_idx', 'mean_value', 'std_value'])
            writer.writerows(rows)


def save_theoretical_validation_csv(
    results_by_seed: Dict[int, Any],
    save_dir: str,
    filename: str = "theoretical_validation.csv"
) -> None:
    """Save theoretical validation data to CSV.

    Args:
        results_by_seed: Dictionary mapping seed to experiment results
        save_dir: Directory to save the CSV
        filename: Name of the CSV file
    """
    csv_path = os.path.join(save_dir, filename)
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'task_pair', 'seed', 'exact_theory', 'bound_theory', 'empirical',
            'alpha', 'v_A_norm', 'v_B_norm', 'Sigma_A_norm'
        ])

        for seed, res in results_by_seed.items():
            for key, data in res.get('theoretical_bounds', {}).items():
                empirical = res.get('empirical_loss_change', {}).get(key, [])
                for i, (exact, bound, comp) in enumerate(zip(
                    data['exact'], data['bound'], data['components']
                )):
                    emp_val = empirical[i] if i < len(empirical) else 0.0
                    writer.writerow([
                        key, seed, exact, bound, emp_val,
                        comp['alpha'], comp['v_A_norm'], comp['v_B_norm'],
                        comp['Sigma_A_spectral_norm']
                    ])


def aggregate_metric_across_seeds(
    results_by_seed: Dict[int, Any],
    metric: str
) -> tuple[Dict[int, List[float]], Dict[int, List[float]]]:
    """Aggregate a metric across seeds.

    Args:
        results_by_seed: Dictionary mapping seed to experiment results
        metric: Name of the metric to aggregate

    Returns:
        means_map: Dictionary mapping task_key to list of mean values
        std_map: Dictionary mapping task_key to list of std values
    """
    means_map: Dict[int, List[float]] = {}
    std_map: Dict[int, List[float]] = {}

    # First pass: accumulate sums
    for seed, res in results_by_seed.items():
        metric_data = res.get(metric)
        if metric_data is None:
            continue
            
        for task_key, values in metric_data.items():
            if task_key not in means_map:
                means_map[task_key] = []
                std_map[task_key] = []
            
            while len(means_map[task_key]) < len(values):
                means_map[task_key].append(0.0)
                std_map[task_key].append(0.0)
            
            for i, val in enumerate(values):
                means_map[task_key][i] += val

    # Compute means
    n_seeds = len(results_by_seed)
    for task_key in means_map:
        means_map[task_key] = [v / n_seeds for v in means_map[task_key]]

    # Compute standard deviations
    for seed, res in results_by_seed.items():
        metric_data = res.get(metric)
        if metric_data is None:
            continue
            
        for task_key, values in metric_data.items():
            for i, val in enumerate(values):
                if i < len(std_map[task_key]):
                    diff = val - means_map[task_key][i]
                    std_map[task_key][i] += diff * diff

    for task_key in std_map:
        std_map[task_key] = [(v / n_seeds) ** 0.5 for v in std_map[task_key]]

    return means_map, std_map


def save_training_metrics_csv(
    exp_dir: str,
    seeds: List[int],
    output_filename: str = "training_metrics_all.csv"
) -> None:
    """Aggregate training metrics from per-seed CSVs into a single file.
    
    Reads training_metrics.csv from each seed folder and computes mean/std
    across seeds for each (metric_name, training_exp, epoch, x_plot) combination.
    
    Args:
        exp_dir: Root experiment directory containing seed_* folders
        seeds: List of seed values that were run
        output_filename: Name of the aggregated output file
    """
    from collections import defaultdict
    import pandas as pd
    
    # Collect data from all seeds
    all_data = []
    
    for seed in seeds:
        seed_dir = os.path.join(exp_dir, f"seed_{seed}")
        csv_path = os.path.join(seed_dir, "training_metrics.csv")
        
        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found, skipping seed {seed}")
            continue
        
        df = pd.read_csv(csv_path)
        df['seed'] = seed
        all_data.append(df)
    
    if not all_data:
        print("No training metrics found to aggregate")
        return
    
    # Combine all data
    combined = pd.concat(all_data, ignore_index=True)
    
    # Group by (metric_name, training_exp, epoch, x_plot) and compute mean/std
    grouped = combined.groupby(['metric_name', 'training_exp', 'epoch', 'x_plot'])['value']
    
    aggregated = grouped.agg(['mean', 'std']).reset_index()
    aggregated.columns = ['metric_name', 'training_exp', 'epoch', 'x_plot', 'mean_value', 'std_value']
    
    # Fill NaN std values with 0 (happens when only one seed)
    aggregated['std_value'] = aggregated['std_value'].fillna(0.0)
    
    # Save aggregated results
    output_path = os.path.join(exp_dir, output_filename)
    aggregated.to_csv(output_path, index=False)
    print(f"Aggregated training metrics saved to {output_path}")


def plot_training_metrics(
    exp_dir: str,
    n_epochs_per_task: int,
    output_dir: str = "training_plots",
    output_format: str = "png"
) -> None:
    """Plot training metrics from aggregated CSV with task boundaries.
    
    Creates one plot per unique metric, with one line per task.
    Adds vertical lines at x_plot values where each new task begins.
    
    Args:
        exp_dir: Root experiment directory containing training_metrics_all.csv
        n_epochs_per_task: Number of epochs per task (used to compute task boundaries)
        output_dir: Subdirectory name for saving plots (default: "training_plots")
        output_format: File format for saving ("png" or "pdf")
    """
    import pandas as pd
    import re
    
    csv_path = os.path.join(exp_dir, "training_metrics_all.csv")
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found, skipping training plots")
        return
    
    df = pd.read_csv(csv_path)
    
    # Create output directory
    plot_dir = os.path.join(exp_dir, output_dir)
    os.makedirs(plot_dir, exist_ok=True)
    
    # Extract unique base metric names (e.g., "accuracy" from "accuracy_task0")
    # Group metrics by their base name
    metric_groups: Dict[str, List[str]] = {}
    for metric_name in df['metric_name'].unique():
        # Extract base name and task number
        match = re.match(r'(.+)_task(\d+)$', metric_name)
        if match:
            base_name = match.group(1)
            if base_name not in metric_groups:
                metric_groups[base_name] = []
            metric_groups[base_name].append(metric_name)
        else:
            # Metrics without task suffix (e.g., "train_loss")
            if metric_name not in metric_groups:
                metric_groups[metric_name] = []
            metric_groups[metric_name].append(metric_name)
    
    # Find task boundaries (x_plot values where training_exp changes)
    task_boundaries = df.groupby('training_exp')['x_plot'].min().tolist()
    
    # Default colors
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    
    for base_metric, metric_names in metric_groups.items():
        fig, ax = plt.subplots(figsize=(10, 5))
        
        for metric_name in sorted(metric_names):
            metric_df = df[df['metric_name'] == metric_name].sort_values('x_plot')
            
            if metric_df.empty:
                continue
            
            # Extract task number for coloring and labeling
            match = re.match(r'.+_task(\d+)$', metric_name)
            if match:
                task_idx = int(match.group(1))
                label = f"Task {task_idx + 1}"
            else:
                task_idx = 0
                label = metric_name
            
            color = colors[task_idx % len(colors)]
            
            x = np.array(metric_df['x_plot'].values)
            y = np.array(metric_df['mean_value'].values)
            yerr = np.array(metric_df['std_value'].values)
            
            # Plot line
            ax.plot(x, y, '-', color=color, linewidth=1.5, label=label)
            
            # Add shaded std region
            ax.fill_between(x, y - yerr, y + yerr, color=color, alpha=0.2)
        
        # Add vertical lines at task boundaries
        for i, boundary in enumerate(task_boundaries):
            ax.axvline(x=boundary, color='gray', linestyle='--', alpha=0.5, linewidth=1)
            # Add task label at the top
            ax.text(boundary, ax.get_ylim()[1], f'T{i+1}', 
                   ha='left', va='bottom', fontsize=8, color='gray')
        
        # Configure plot
        title = base_metric.replace('_', ' ').title()
        ax.set_title(f"{title} During Training")
        ax.set_xlabel("Training Step (x_plot)")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.25)
        ax.legend(loc='best', fontsize=8)
        
        plt.tight_layout()
        
        # Save plot
        filepath = os.path.join(plot_dir, f"{base_metric}_training.{output_format}")
        fig.savefig(filepath, dpi=150, bbox_inches="tight")
        plt.close(fig)
    
    print(f"Training plots saved to {plot_dir}")


def summarize_metric_map(mean_map: Mapping[int, List[float]]) -> Dict[str, float]:
    """Summarize a task-metric map into final and forgetting averages."""
    final_values = []
    forgetting_values = []

    for task_idx, values in mean_map.items():
        if not values:
            continue

        final_values.append(float(values[-1]))

        learned_stage = task_idx + 1
        if learned_stage < len(values):
            learned_value = float(values[learned_stage])
            final_value = float(values[-1])
            if abs(learned_value) > 1e-12:
                forgetting_values.append(1.0 - (final_value / learned_value))

    return {
        "final_average": float(np.mean(final_values)) if final_values else float("nan"),
        # For metrics without a trajectory-compatible forgetting definition
        # (e.g., a single value per key), return 0.0 instead of NaN so
        # downstream CSVs/heatmaps remain numeric.
        "forgetting_average": float(np.mean(forgetting_values)) if forgetting_values else 0.0,
    }


def compute_metric_summaries(
    results_by_seed: Dict[int, Any],
    metrics: List[str],
) -> Dict[str, Dict[str, float]]:
    """Compute scalar summaries for each metric from seed-aggregated trajectories."""
    summaries: Dict[str, Dict[str, float]] = {}
    for metric in metrics:
        mean_map, _ = aggregate_metric_across_seeds(results_by_seed, metric)
        if not mean_map:
            continue
        summaries[metric] = summarize_metric_map(mean_map)
    return summaries


def _plot_single_heatmap(
    grid_values: np.ndarray,
    overlap_values: List[float],
    importance_values: List[float],
    metric: str,
    summary_kind: str,
    save_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    image = ax.imshow(
        grid_values,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        extent=[
            min(overlap_values),
            max(overlap_values),
            min(importance_values),
            max(importance_values),
        ],
    )
    ax.set_xlabel("Overlap")
    ax.set_ylabel("Importance sharing")
    ax.set_title(f"{metric} ({summary_kind})")
    fig.colorbar(image, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_grid_heatmaps(
    grid_cell_summaries: Dict[Tuple[float, float], Dict[str, Dict[str, float]]],
    overlap_values: List[float],
    importance_values: List[float],
    save_dir: str,
) -> None:
    """Save per-metric heatmaps for final and forgetting summaries."""
    os.makedirs(save_dir, exist_ok=True)

    metrics = sorted({
        metric_name
        for metric_dict in grid_cell_summaries.values()
        for metric_name in metric_dict.keys()
    })
    summary_kinds = ["final_average", "forgetting_average"]

    for metric in metrics:
        for summary_kind in summary_kinds:
            grid = np.full((len(importance_values), len(overlap_values)), np.nan, dtype=float)

            for y_idx, importance in enumerate(importance_values):
                for x_idx, overlap in enumerate(overlap_values):
                    cell_key = (float(overlap), float(importance))
                    cell = grid_cell_summaries.get(cell_key, {})
                    value = cell.get(metric, {}).get(summary_kind, float("nan"))
                    grid[y_idx, x_idx] = value

            if np.all(np.isnan(grid)):
                continue

            filename = f"{metric}_heatmap_{summary_kind}.png"
            _plot_single_heatmap(
                grid_values=grid,
                overlap_values=overlap_values,
                importance_values=importance_values,
                metric=metric,
                summary_kind=summary_kind,
                save_path=os.path.join(save_dir, filename),
            )
