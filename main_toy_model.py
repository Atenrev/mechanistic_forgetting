#!/usr/bin/env python3
"""Main entry point for toy model continual learning experiments.

This script orchestrates the experiment by:
1. Parsing command-line arguments
2. Running experiments across multiple seeds
3. Aggregating results and generating plots

Usage:
    python main_toy_model.py --n_tasks 5 --n_epochs 1000 --seeds 1 42
"""

import os
import random
from itertools import product
from typing import Any, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from crosscoder_utilities.utils import plot_task_metrics
from toy_experiments.cli import parse_args, build_experiment_name
from toy_experiments.experiment import run_experiments
from toy_experiments.visualization import (
    aggregate_metric_across_seeds,
    compute_metric_summaries,
    save_training_metrics_csv,
    plot_theoretical_vs_empirical,
    plot_training_metrics,
    save_metrics_csv,
    save_grid_heatmaps,
    save_theoretical_validation_csv,
    save_joint_metrics_csv,
)


def set_random_seeds(seed: int) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_all_seeds(args, exp_dir: str) -> Dict[int, Any]:
    """Run experiments across all specified seeds in parallel.

    Args:
        args: Parsed command-line arguments
        exp_dir: Output directory for saving results

    Returns:
        Dictionary mapping seed to experiment results
    """
    results_by_seed: Dict[int, Any] = {}

    def run_single_seed(seed: int) -> Tuple[int, Any]:
        print(f"\nRunning experiment with seed={seed}")
        # Note: set_random_seeds in threads might be problematic for global generators,
        # but here we follow the user directive to use threads.
        set_random_seeds(seed)
        
        # Create seed-specific directory for per-epoch metrics
        seed_dir = os.path.join(exp_dir, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)

        results = run_experiments(
            m_dims=args.m_dims,
            n_tasks=args.n_tasks,
            total_features=args.total_features,
            n_epochs=args.n_epochs,
            n_samples=args.n_samples,
            overlap_type=args.overlap,
            importance_sharing=args.importance,
            n_heads=args.n_heads,
            phi_depth=args.phi_depth,
            phi_nonlinear=args.phi_nonlinear,
            study_layer=args.study_layer,
            train_heads=args.train_heads,
            alpha=args.alpha,
            save_dir=seed_dir,
            log_interval=getattr(args, 'log_interval', 10),
            training_mode=getattr(args, 'training_mode', 'sequential'),
            device=getattr(args, 'device', None),
            run_joint=getattr(args, 'run_joint', False),
            lr=getattr(args, 'lr', 0.001)
        )
        return seed, results

    max_workers = getattr(args, 'max_threads', len(args.seeds)) or len(args.seeds)
    print(f"Running across {len(args.seeds)} seeds using {max_workers} threads...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results_list = list(executor.map(run_single_seed, args.seeds))

    for seed, results in results_list:
        results_by_seed[seed] = results
        print(f"Seed {seed} final test losses per task: {results['test_loss']}")

    return results_by_seed


def save_results(
    results_by_seed: Dict[int, Any],
    args,
    exp_dir: str
) -> None:
    """Save all results and generate plots.

    Args:
        results_by_seed: Dictionary mapping seed to results
        args: Parsed command-line arguments
        exp_dir: Output directory
    """
    metrics_to_plot = [
        'capacity', 'capacity_norm', 
        'capacity_inter', 'capacity_norm_inter',
        'capacity_readout',
        'arrangement_distortion',
        'gamma', 'norm',
        'accuracy', 'accuracy_probe', 'accuracy_leastgamma',
        'mse', 'mse_probe', 'mse_leastgamma',
        'cka_within_task', 'cka_cross_task', 'cka_consecutive',
        'effective_rank'

    ]

    # Create task_plots directory for task-level metrics
    task_plots_dir = os.path.join(exp_dir, "task_plots")
    os.makedirs(task_plots_dir, exist_ok=True)

    # Generate task-level plots for each metric
    for metric in metrics_to_plot:
        mean_map, std_map = aggregate_metric_across_seeds(results_by_seed, metric)
        if mean_map:
            plot_task_metrics(
                mean_map, std=std_map, metric=metric,
                start_at_zero=True, save_dir=task_plots_dir
            )

    # Save aggregated CSV files
    save_metrics_csv(results_by_seed, metrics_to_plot, exp_dir)
    save_theoretical_validation_csv(results_by_seed, exp_dir)
    save_joint_metrics_csv(results_by_seed, exp_dir)
    
    # Aggregate training metrics across seeds
    save_training_metrics_csv(exp_dir, args.seeds)
    
    # Generate training plots (with task boundary vertical lines)
    plot_training_metrics(
        exp_dir=exp_dir,
        n_epochs_per_task=args.n_epochs,
        output_dir="training_plots"
    )
    
    # Generate theoretical validation plot
    plot_theoretical_vs_empirical(results_by_seed, exp_dir)


def _resolve_grid_axis(
    explicit_values: List[float] | None,
    grid_steps: int | None,
    fallback_single: float
) -> List[float]:
    if explicit_values is not None and len(explicit_values) > 0:
        axis = [float(v) for v in explicit_values]
    elif grid_steps is not None and grid_steps > 0:
        axis = [float(v) for v in np.linspace(0.0, 1.0, grid_steps)]
    else:
        axis = [float(fallback_single)]

    axis = sorted({round(v, 10) for v in axis})
    for value in axis:
        if value < 0.0 or value > 1.0:
            raise ValueError(f"Grid values must be in [0,1], got {value}")
    return axis


def _save_grid_summary_csv(
    grid_cell_summaries: Dict[Tuple[float, float], Dict[str, Dict[str, float]]],
    exp_dir: str,
) -> None:
    import csv

    rows = []
    for (overlap, importance), metric_summary in sorted(grid_cell_summaries.items()):
        for metric_name, summary in metric_summary.items():
            rows.append([
                overlap,
                importance,
                metric_name,
                summary.get("final_average", float("nan")),
                summary.get("forgetting_average", float("nan")),
            ])

    if not rows:
        return

    output_path = os.path.join(exp_dir, "grid_metric_summaries.csv")
    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "overlap",
            "importance",
            "metric_name",
            "final_average_mean_across_tasks_and_seeds",
            "forgetting_average_mean_across_tasks_and_seeds",
        ])
        writer.writerows(rows)


def run_grid_experiments(args, exp_dir: str) -> None:
    overlap_values = _resolve_grid_axis(args.overlap_values, args.grid_steps, args.overlap)
    importance_values = _resolve_grid_axis(args.importance_values, args.grid_steps, args.importance)

    print(
        f"Running grid sweep with {len(overlap_values)} overlap values and "
        f"{len(importance_values)} importance values"
    )

    grid_cell_summaries: Dict[Tuple[float, float], Dict[str, Dict[str, float]]] = {}
    for overlap, importance in product(overlap_values, importance_values):
        cell_tag = f"overlap={overlap:.4f}_importance={importance:.4f}"
        cell_dir = os.path.join(exp_dir, cell_tag)
        os.makedirs(cell_dir, exist_ok=True)
        print(f"\n=== Grid cell: {cell_tag} ===")

        original_overlap = args.overlap
        original_importance = args.importance
        args.overlap = overlap
        args.importance = importance

        try:
            results_by_seed = run_all_seeds(args, cell_dir)
            save_results(results_by_seed, args, cell_dir)
            metrics_for_summary = [
                'capacity', 'capacity_norm', 
                'capacity_inter', 'capacity_norm_inter',
                'capacity_readout',
                'arrangement_distortion',
                'gamma', 'norm',
                'accuracy', 'accuracy_probe', 'accuracy_leastgamma',
                'mse', 'mse_probe', 'mse_leastgamma',
                'cka_within_task', 'cka_cross_task', 'cka_consecutive',
                'effective_rank'
            ]
            grid_cell_summaries[(float(overlap), float(importance))] = compute_metric_summaries(
                results_by_seed, metrics_for_summary
            )
        finally:
            args.overlap = original_overlap
            args.importance = original_importance

    _save_grid_summary_csv(grid_cell_summaries, exp_dir)
    heatmap_dir = os.path.join(exp_dir, "grid_heatmaps")
    save_grid_heatmaps(grid_cell_summaries, overlap_values, importance_values, heatmap_dir)
    print(f"Grid heatmaps saved to {heatmap_dir}")


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # Create output directory
    exp_name = build_experiment_name(args)
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    print(f"\nSaving results and plots to {exp_dir}")

    is_grid_mode = (
        args.grid_steps is not None
        or (args.overlap_values is not None and len(args.overlap_values) > 0)
        or (args.importance_values is not None and len(args.importance_values) > 0)
    )

    if is_grid_mode:
        run_grid_experiments(args, exp_dir)
    else:
        # Run experiments
        results_by_seed = run_all_seeds(args, exp_dir)

        # Save results and plots
        save_results(results_by_seed, args, exp_dir)

    print(f"\nExperiment complete. Results saved to {exp_dir}")


if __name__ == "__main__":
    main()
