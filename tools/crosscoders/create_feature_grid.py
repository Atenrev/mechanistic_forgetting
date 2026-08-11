import argparse
import os
import re

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import sys
from pathlib import Path
# This script should be run from the root of the project
sys.path.append(str(Path(__file__).parent.parent))


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create a feature grid visualization from task heatmaps."
    )
    parser.add_argument(
        "--base-dir", type=str, default="results/visualizations/layerm1",
        help="Base directory containing task subdirectories (default: results/visualizations/layerm1)"
    )
    parser.add_argument(
        "--n-tasks", type=int, default=5,
        help="Number of tasks to visualize (default: 5)"
    )
    parser.add_argument(
        "--n-features", type=int, default=5,
        help="Number of features to visualize (default: 5)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="results/visualizations/layerm1_summary.png",
        help="Output path for the summary figure (default: results/visualizations/layerm1_summary.png)"
    )
    parser.add_argument(
        "--hide-first-column", action="store_true",
        help="Hide the first column containing feature IDs"
    )
    return parser.parse_args()


def setup_matplotlib():
    """Configure matplotlib parameters."""
    params = {'text.usetex': True, 'font.size': 8}
    plt.rcParams.update(params)


def get_concept_dirs(task_dir, n_features):
    """Get sorted list of concept directories, limited to n_features."""
    dirs = [d for d in os.listdir(task_dir) if d.startswith("top")]
    dirs = sorted(dirs, key=lambda x: int(re.search(r"top(\d+)", x).group(1)))
    return dirs[:n_features]


def load_heatmap_image(concept_dir, task_idx):
    """Load a heatmap image for a given task index."""
    pattern = f"data_{task_idx}_heatmap_0.png"
    path = os.path.join(concept_dir, pattern)
    if not os.path.exists(path):
        return None
    return Image.open(path)


def create_figure(n_tasks, n_features, show_first_column):
    """Create and configure the figure and axes."""
    ncols = n_tasks + 1 if show_first_column else n_tasks
    nrows = n_features

    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols,
        figsize=(0.6 * ncols, 0.6 * nrows + 0.1),
        gridspec_kw={'wspace': 0.15, 'hspace': 0.15}
    )

    if nrows == 1:
        axes = axes[np.newaxis, :]

    plt.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01)

    return fig, axes, ncols


def add_headers(fig, ncols, n_tasks, show_first_column):
    """Add header text to the figure."""
    header_ax = fig.add_axes([0, 0.88, 1, 0.12], frameon=False)
    header_ax.set_xlim(0, ncols)
    header_ax.set_ylim(0, 1)
    header_ax.axis("off")

    for t in range(n_tasks):
        col = t + 1 if show_first_column else t
        x = col + 0.5
        header_ax.text(x, 0.5, f"Task {t + 1}",
                       ha="center", va="center",
                       fontsize=8, fontweight="bold")

    if show_first_column:
        header_ax.text(0.5, 0.5, "Feature ID",
                       ha="center", va="center",
                       fontsize=8, fontweight="bold")


def populate_heatmaps(axes, base_dir, n_tasks, n_features, show_first_column):
    """Populate the grid with heatmap images."""
    t_task = 0
    task_dir = os.path.join(base_dir, f"task_{t_task}")

    top_dirs = get_concept_dirs(task_dir, n_features)
    for f_idx, top_dir in enumerate(top_dirs):
        concept_dir = os.path.join(task_dir, top_dir)
        for t_data in range(n_tasks):
            row = f_idx
            col = t_data + 1 if show_first_column else t_data
            ax = axes[row, col]
            img = load_heatmap_image(concept_dir, t_data)
            if img is not None:
                ax.imshow(img, aspect='equal')
            else:
                ax.set_facecolor("#e0e0e0")
            configure_axis(ax)


def populate_feature_labels(axes, base_dir, n_features):
    """Populate the first column with feature ID labels."""
    t_task = 0
    task_dir = os.path.join(base_dir, f"task_{t_task}")

    if not os.path.isdir(task_dir):
        return

    top_dirs = get_concept_dirs(task_dir, n_features)

    for f_idx in range(n_features):
        feature_id = None
        if len(top_dirs) > f_idx:
            name = top_dirs[f_idx]
            m = re.search(r"_(\d+)$", name)
            if m:
                feature_id = m.group(1)

        if feature_id is None:
            feature_id = str(f_idx + 1)

        ax = axes[f_idx, 0]
        ax.text(0.5, 0.5, f"Feature\n{feature_id}",
                ha="center", va="center",
                fontsize=8)
        ax.set_facecolor("white")
        configure_axis(ax)


def configure_axis(ax):
    """Configure an axis to hide ticks, spines, and grid."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ["top", "right", "left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.grid(False)
    ax.set_adjustable('box')


def main():
    """Main function to create the feature grid visualization."""
    args = parse_args()

    show_first_column = not args.hide_first_column

    setup_matplotlib()

    fig, axes, ncols = create_figure(args.n_tasks, args.n_features, show_first_column)
    add_headers(fig, ncols, args.n_tasks, show_first_column)
    populate_heatmaps(axes, args.base_dir, args.n_tasks, args.n_features, show_first_column)

    if show_first_column:
        populate_feature_labels(axes, args.base_dir, args.n_features)

    plt.savefig(args.output, dpi=300, pad_inches=0.02)
    plt.close()
    print(f"Saved summary matrix to {args.output}")


if __name__ == "__main__":
    main()
