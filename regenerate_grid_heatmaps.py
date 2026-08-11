#!/usr/bin/env python3
"""Regenerate grid heatmaps from existing grid_metric_summaries.csv files.

This script reads the grid_metric_summaries.csv file from an experiment directory
and regenerates all heatmaps without re-running the training.

Usage:
    python regenerate_grid_heatmaps.py --results_dir results/toy_model_paperdefaults_grid5_3seeds/mode=...
    python regenerate_grid_heatmaps.py --results_dir results/toy_model_paperdefaults_grid5_3seeds/mode=... --output_format pdf --fig_size 1.5 1.2 --no_title
"""

import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

# ---- CONFIG ----

replacements = {
    "F-capacity norm": r"$\Delta$Overlap",
    "F-capacity_norm": r"$\Delta$Overlap",
    "F-capacities norm": r"$\Delta$Overlap",
    "F-capacities_norm": r"$\Delta$Overlap",
    "capacities norm": "Overlap",
    "capacities_norm": "Overlap",
    "capacity norm": "Overlap",
    "capacity_norm": "Overlap",
    "F-gammas": "Misalignment",
    "F-gamma": "Misalignment",
    "gammas": "Alignment",
    "gamma": "Alignment",
    "F-norm": "Fading",
    "F-norms": "Fading",
    "F-accuracy": "Acc. Forgetting",
    "F-capacity": "Cap. Degradation",
    "betas": "Contribution",
    "accuracy": "Avg Accuracy",
    "F-accuracy_probe": "Probe Acc. Forgetting",
}


def get_final_metric_name(metric: str, forgetting: bool = False) -> str:
    """Return the user-facing metric name based on replacements mapping.
    If forgetting is True, prefer the 'F-' prefixed mapping when available.
    """
    metric = metric.lower()
    if forgetting:
        key = f"F-{metric}"
        return replacements.get(key, replacements.get(metric, key))
    return replacements.get(metric, metric)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Regenerate grid heatmaps from grid_metric_summaries.csv"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory containing grid_metric_summaries.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for heatmaps (default: {results_dir}/grid_heatmaps)",
    )
    parser.add_argument(
        "--output_format",
        type=str,
        default="png",
        choices=["png", "pdf", "svg"],
        help="Output format for heatmaps (default: png)",
    )
    parser.add_argument(
        "--fig_size",
        type=float,
        nargs=2,
        default=None,
        metavar=("WIDTH_SCALE", "HEIGHT_SCALE"),
        help="Figure size (default: 1.3 1.1)",
    )
    parser.add_argument(
        "--no_title",
        action="store_true",
        help="Remove title from heatmaps for tighter figures",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="DPI for output images (default: 150)",
    )
    return parser.parse_args()


def load_grid_summary(csv_path: str) -> pd.DataFrame:
    """Load grid metric summaries from CSV.
    
    Args:
        csv_path: Path to grid_metric_summaries.csv
        
    Returns:
        DataFrame with columns: overlap, importance, metric_name, 
                                final_average_mean_across_tasks_and_seeds,
                                forgetting_average_mean_across_tasks_and_seeds
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Grid summary CSV not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"Loaded grid summary with {len(df)} rows")
    print(f"Metrics found: {sorted(df['metric_name'].unique())}")
    
    return df


def extract_grid_structure(df: pd.DataFrame) -> Tuple[List[float], List[float]]:
    """Extract overlap and importance values from the grid.
    
    Args:
        df: DataFrame with grid summaries
        
    Returns:
        Tuple of (overlap_values, importance_values)
    """
    overlap_values = sorted(df['overlap'].unique())
    importance_values = sorted(df['importance'].unique())
    
    print(f"Grid dimensions: {len(overlap_values)} overlap × {len(importance_values)} importance")
    print(f"Overlap values: {overlap_values}")
    print(f"Importance values: {importance_values}")
    
    return overlap_values, importance_values


def build_grid_cell_summaries(
    df: pd.DataFrame
) -> Dict[Tuple[float, float], Dict[str, Dict[str, float]]]:
    """Convert DataFrame to grid_cell_summaries format.
    
    Args:
        df: DataFrame with grid summaries
        
    Returns:
        Dictionary mapping (overlap, importance) to metric summaries
    """
    summaries = {}
    
    for _, row in df.iterrows():
        cell_key = (float(row['overlap']), float(row['importance']))
        metric_name = row['metric_name']
        
        if cell_key not in summaries:
            summaries[cell_key] = {}
        
        summaries[cell_key][metric_name] = {
            'final_average': float(row['final_average_mean_across_tasks_and_seeds']),
            'forgetting_average': float(row['forgetting_average_mean_across_tasks_and_seeds']),
        }
    
    return summaries


def plot_single_heatmap(
    grid_values: np.ndarray,
    overlap_values: List[float],
    importance_values: List[float],
    metric: str,
    summary_kind: str,
    save_path: str,
    fig_size: Tuple[float, float] = (1.3, 1.1),
    show_title: bool = True,
    dpi: int = 150,
) -> None:
    """Plot and save a single heatmap.
    
    Args:
        grid_values: 2D array of values (importance × overlap)
        overlap_values: List of overlap values (x-axis)
        importance_values: List of importance values (y-axis)
        metric: Metric name
        summary_kind: Summary type (final_average or forgetting_average)
        save_path: Path to save the figure
        fig_size: Figure size (width, height) in inches
        show_title: Whether to show the title
        dpi: DPI for output image
    """
    # Legend scale: -1 to 1 except for accuracy and CKA
    if "cka" in metric.lower():
        vmin, vmax = 0, 1
        base_cmap = plt.get_cmap("PiYG_r")
        if summary_kind == "forgetting_average":
            # 0 (no forgetting) -> White, 1 (max forgetting) -> Red
            cmap = mcolors.LinearSegmentedColormap.from_list(
                "cka_forgetting_cmap", [base_cmap(0.5), base_cmap(1.0)]
            )
        else:
            # 1 (max similarity) -> White, 0 (no similarity) -> Red
            # This follows "white at 1 and red at 0"
            cmap = mcolors.LinearSegmentedColormap.from_list(
                "cka_final_cmap", [base_cmap(1.0), base_cmap(0.5)]
            )
    elif "accuracy" in metric.lower():
        vmin, vmax = 0, 1
        base_cmap_name = "PiYG_r" if summary_kind == "forgetting_average" else "PiYG"
        base_cmap = plt.get_cmap(base_cmap_name)
        # We want sequential: White (0.5) to Green/Pink (1.0)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "truncated_cmap", [base_cmap(0.5), base_cmap(1.0)]
        )
    elif "gamma" in metric.lower() and summary_kind == "forgetting_average":
        vmin, vmax = -1, 1
        base_cmap = plt.get_cmap("PiYG_r")
        # For gamma forgetting (misalignment), white when it's close to 0 and red when it increases to 1 or -1
        # Pink is base_cmap(1.0), White is base_cmap(0.5)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "gamma_forgetting_cmap", [base_cmap(1.0), base_cmap(0.5), base_cmap(1.0)]
        )
    else:
        vmin, vmax = -1, 1
        cmap = "PiYG_r" if summary_kind == "forgetting_average" else "PiYG"

    fig, ax = plt.subplots(figsize=fig_size)
    image = ax.imshow(
        grid_values,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[
            min(overlap_values),
            max(overlap_values),
            min(importance_values),
            max(importance_values),
        ],
    )
    ax.set_xlabel("Feat. Overlap")
    ax.set_ylabel("Contr. Alignment")
    
    display_name = get_final_metric_name(metric, forgetting=(summary_kind == "forgetting_average"))
    
    if "cka" in metric.lower():
        if summary_kind == "forgetting_average":
            display_name = "CKA forgetting"
        else:
            display_name = "CKA"
    
    if show_title:
        if "cka" in metric.lower():
            ax.set_title(display_name)
        else:
            ax.set_title(f"{display_name}")
    
    fig.colorbar(image, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {save_path}")


def save_grid_heatmaps(
    grid_cell_summaries: Dict[Tuple[float, float], Dict[str, Dict[str, float]]],
    overlap_values: List[float],
    importance_values: List[float],
    save_dir: str,
    output_format: str = "png",
    fig_size: Tuple[float, float] = (1.3, 1.1),
    show_title: bool = True,
    dpi: int = 150,
) -> None:
    """Save per-metric heatmaps for final and forgetting summaries.
    
    Args:
        grid_cell_summaries: Dictionary mapping (overlap, importance) to metric summaries
        overlap_values: List of overlap values
        importance_values: List of importance values
        save_dir: Directory to save heatmaps
        output_format: Output format (png, pdf, svg)
        fig_size: Figure size (width, height) in inches
        show_title: Whether to show titles on heatmaps
        dpi: DPI for output images
    """
    os.makedirs(save_dir, exist_ok=True)

    metrics = sorted({
        metric_name
        for metric_dict in grid_cell_summaries.values()
        for metric_name in metric_dict.keys()
    })
    summary_kinds = ["final_average", "forgetting_average"]

    print(f"\nGenerating heatmaps for {len(metrics)} metrics...")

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
                print(f"Skipping {metric} ({summary_kind}) - all NaN")
                continue

            filename = f"{metric}_heatmap_{summary_kind}.{output_format}"
            plot_single_heatmap(
                grid_values=grid,
                overlap_values=overlap_values,
                importance_values=importance_values,
                metric=metric,
                summary_kind=summary_kind,
                save_path=os.path.join(save_dir, filename),
                fig_size=fig_size,
                show_title=show_title,
                dpi=dpi,
            )


def main():
    """Main entry point."""
    args = parse_args()

    # Options for plots
    params = {
        'text.usetex': True,
        'font.size': 8,
    }
    plt.rcParams.update(params)
    
    # Resolve paths
    results_dir = os.path.abspath(args.results_dir)
    csv_path = os.path.join(results_dir, "grid_metric_summaries.csv")
    
    if args.output_dir is None:
        output_dir = os.path.join(results_dir, "grid_heatmaps")
    else:
        output_dir = os.path.abspath(args.output_dir)
    
    # Determine figure size
    if args.fig_size is None:
        fig_size = (1.8, 1.5) 
    else:
        fig_size = (args.fig_size[0], args.fig_size[1])
    
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Output format: {args.output_format}")
    print(f"Figure size: {fig_size[0]:.1f} × {fig_size[1]:.1f} inches")
    print(f"Show titles: {not args.no_title}")
    print(f"DPI: {args.dpi}")
    
    # Load data
    df = load_grid_summary(csv_path)
    
    # Extract grid structure
    overlap_values, importance_values = extract_grid_structure(df)
    
    # Build grid cell summaries
    grid_cell_summaries = build_grid_cell_summaries(df)
    
    # Generate heatmaps
    save_grid_heatmaps(
        grid_cell_summaries=grid_cell_summaries,
        overlap_values=overlap_values,
        importance_values=importance_values,
        save_dir=output_dir,
        output_format=args.output_format,
        fig_size=fig_size,
        show_title=not args.no_title,
        dpi=args.dpi,
    )
    
    print(f"\nDone! Heatmaps saved to: {output_dir}")


if __name__ == "__main__":
    main()
