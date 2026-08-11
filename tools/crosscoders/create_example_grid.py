import argparse
import os
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description="Create a grid of original images and corresponding heatmaps for each task.")
    parser.add_argument(
        "--n-tasks", type=int, default=5,
        help="Number of tasks to visualize (default: 5)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="results/visualizations/example_grid.pdf",
        help="Output path for the summary figure (default: results/visualizations/example_grid.pdf)"
    )
    parser.add_argument(
        "--original-dir", type=str, default="results/visualizations_feature_original",
        help="Directory containing original images (default: results/visualizations_feature_original)"
    )
    parser.add_argument(
        "--heatmap-dir", type=str, default="results/visualizations/layerm1",
        help="Directory containing heatmap images (default: results/visualizations/layerm1)"
    )
    parser.add_argument(
        "--concept-id", type=int, default=178,
        help="Concept ID to use for heatmap images (default: 178)"
    )
    return parser.parse_args()


def load_image(path):
    if not os.path.exists(path):
        return None
    return Image.open(path)


def create_figure(n_tasks):
    fig, axes = plt.subplots(nrows=2, ncols=n_tasks, figsize=(0.8 * n_tasks, 2))
    plt.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.1, hspace=0.1)
    return fig, axes


def main():
    args = parse_args()
    fig, axes = create_figure(args.n_tasks)

    # First row: original images
    for t in range(args.n_tasks):
        orig_path = os.path.join(
            args.original_dir,
            f"task_0",
            f"top0_concept_{args.concept_id}",
            f"data_{t}_heatmap_0.png"
        )
        img = load_image(orig_path)
        ax = axes[0, t]
        if img is not None:
            ax.imshow(img)
        else:
            ax.set_facecolor("#e0e0e0")
        ax.set_title(f"Task {t+1}", fontsize=8, pad=3)
        ax.axis("off")

    # Second row: heatmaps
    for t in range(args.n_tasks):
        heatmap_path = os.path.join(
            args.heatmap_dir,
            f"task_0",
            f"top0_concept_{args.concept_id}",
            f"data_{t}_heatmap_0.png"
        )
        img = load_image(heatmap_path)
        ax = axes[1, t]
        if img is not None:
            ax.imshow(img)
        else:
            ax.set_facecolor("#e0e0e0")
        ax.axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=8)
    axes[1, 0].set_ylabel("Heatmap", fontsize=8)
    
    for t in range(args.n_tasks):
        pos1 = axes[0, t].get_position()  # Get the original position
        pos2 = axes[1, t].get_position()
        gap = pos2.y0 - pos1.y1     # Calculate the gap between the subplots
        gap = gap/8
        axes[0, t].set_position([pos1.x0, pos1.y0, pos1.width, pos1.height])
        axes[1, t].set_position([pos2.x0, pos2.y0 - gap, pos2.width, pos2.height])

    plt.savefig(args.output, dpi=300, bbox_inches='tight', pad_inches=0.0)
    plt.close()
    print(f"Saved example grid to {args.output}")

if __name__ == "__main__":
    main()
