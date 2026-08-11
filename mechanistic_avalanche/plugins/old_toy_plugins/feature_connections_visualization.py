import os
import torch
from avalanche.core import SupervisedPlugin
from ...common.visual import plot_feature_connections


class FeatureConnectionsVisualizationPlugin(SupervisedPlugin):
    """
    A plugin that visualizes feature connections after each experience and stores the plot.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.experience_counter = 0

    @torch.no_grad()
    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model

        # for name, module in model.named_modules():
        #     if isinstance(module, torch.nn.Linear):
        #         # Assuming the model has a method to get the weight matrix
        #         weight_matrix = module.weight.data
        #         feature_names = [f"F{i}" for i in range(weight_matrix.shape[1])]

        #         save_path = os.path.join(
        #             self.results_dir, f"feature_connections_exp_{self.experience_counter}.png"
        #         )
        #         plot_feature_connections(weight_matrix, feature_names, save_path=save_path, show=False)
                
        for name, parameter in model.named_parameters():
            if "W" in name:
                # Assuming the model has a method to get the weight matrix
                weight_matrix = parameter.data
                feature_names = [
                    f"F{i}" for i in range(weight_matrix.shape[1])
                ]

                save_path = os.path.join(
                    self.results_dir, f"feature_connections_exp_{self.experience_counter}.png"
                )
                plot_feature_connections(weight_matrix, feature_names, save_path=save_path, show=False)


__all__ = [
    "FeatureConnectionsVisualizationPlugin",
]
