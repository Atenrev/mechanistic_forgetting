import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from avalanche.core import SupervisedPlugin

import numpy as np
import matplotlib.pyplot as plt


def plot_matrix_and_bias(matrix, bias, matrix_label="WᵗW", bias_label="Bias", save_path="matrix_and_bias.png"):
    """
    Plots a matrix and a bias vector side by side.
    - Matrix: red (positive), blue (negative), transparent by magnitude
    - Bias: same color logic
    - Adds labels above matrix and bias
    """
    matrix = np.array(matrix)
    bias = np.array(bias).reshape(-1, 1)

    assert matrix.shape[0] == bias.shape[0], "Matrix and bias must have same number of rows"

    # max_val = max(np.max(np.abs(matrix)), np.max(np.abs(bias)), 1e-9)  # avoid div-by-zero
    max_val = 1

    def colorize(values):
        rgba = np.zeros((*values.shape, 4))
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                val = values[i, j]
                alpha = abs(val) / max_val
                if val > 0:
                    rgba[i, j] = [1, 0, 0, alpha]  # red
                elif val < 0:
                    rgba[i, j] = [0, 0, 1, alpha]  # blue
                else:
                    rgba[i, j] = [1, 1, 1, 0]  # transparent white
        return rgba

    matrix_img = colorize(matrix)
    bias_img = colorize(bias)

    # Add a vertical gap column (transparent) between matrix and bias
    gap = np.ones((matrix.shape[0], 1, 4)) * [1, 1, 1, 0]

    # Combine into one image horizontally
    combined_img = np.concatenate([matrix_img, gap, bias_img], axis=1)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(combined_img, interpolation='nearest')
    ax.axis('off')

    # Add top labels
    ax.text(
        x=matrix.shape[1] / 2 - 0.5,
        y=-0.6,
        s=matrix_label,
        fontsize=12,
        ha='center',
        va='bottom'
    )
    ax.text(
        x=matrix.shape[1] + 1,  # gap + bias
        y=-0.6,
        s=bias_label,
        fontsize=12,
        ha='center',
        va='bottom'
    )

    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


class MatrixVisualizationPlugin(SupervisedPlugin):
    """
    A plugin that visualizes the matrix W^T * W and bias after each experience and stores the combined plot.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.experience_counter = 0

    @torch.no_grad()
    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model

        if hasattr(model, "W") and hasattr(model, "b_final"):
            gram_matrix = model.gram().cpu().numpy()
            bias = model.b_final.cpu().numpy().flatten()
    
            combined_save_path = os.path.join(
                self.results_dir, f"matrix_and_bias_visualization_exp_{self.experience_counter}.png"
            )
            plot_matrix_and_bias(gram_matrix, bias, save_path=combined_save_path)


__all__ = [
    "MatrixVisualizationPlugin",
]
