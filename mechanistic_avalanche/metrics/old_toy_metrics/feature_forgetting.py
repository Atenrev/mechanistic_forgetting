import os
import torch
from avalanche.core import SupervisedPlugin
from ...common.visual import plot_metric_over_time
from ...common.utils import compute_fractional_dims


class ToyFeatureForgettingPlugin(SupervisedPlugin):
    """
    A plugin that computes and tracks the feature forgetting metric per layer.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.feature_forgetting_per_layer = {}
        self.previous_fractional_dims = {}
        self.experience_counter = 0

    @torch.no_grad()
    def compute_feature_forgetting(self, model):
        """
        Compute the feature forgetting metric for each layer using fractional dimensions.
        """
        for name, parameter in model.named_parameters():
            if "W" in name:
                weight_matrix = parameter.data
                current_dims = compute_fractional_dims(weight_matrix)
                if name in self.previous_fractional_dims:
                    forgetting = [
                        max(0, prev_dim - curr_dim)
                        for prev_dim, curr_dim in zip(self.previous_fractional_dims[name], current_dims)
                    ]
                    self.feature_forgetting_per_layer[name].append(forgetting)
                self.previous_fractional_dims[name] = current_dims

        if hasattr(model, "W"):
            name = "W_prop"
            weight_matrix = model.W.data
            current_dims = compute_fractional_dims(weight_matrix)
            if name in self.previous_fractional_dims:
                forgetting = [
                    max(0, prev_dim - curr_dim)
                    for prev_dim, curr_dim in zip(self.previous_fractional_dims[name], current_dims)
                ]
                self.feature_forgetting_per_layer[name].append(forgetting)
            self.previous_fractional_dims[name] = current_dims

    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model
        self.compute_feature_forgetting(model)

    def before_training(self, strategy, *args, **kwargs):
        if self.experience_counter > 0:
            return

        model = strategy.model
        self.feature_forgetting_per_layer = {}
        
        for name, _ in model.named_parameters():
            if "W" in name:
                self.feature_forgetting_per_layer[name] = []
            
        if hasattr(model, "W"):
            self.feature_forgetting_per_layer["W_prop"] = []
            
        self.previous_fractional_dims = {}
        
        for name, parameter in model.named_parameters():
            if "W" in name:
                weight_matrix = parameter
                current_dims = compute_fractional_dims(weight_matrix)
                self.previous_fractional_dims[name] = current_dims
                self.feature_forgetting_per_layer[name].append([0] * len(self.previous_fractional_dims.get(name, [])))

        if hasattr(model, "W"):
            name = "W_prop"
            weight_matrix = model.W
            current_dims = compute_fractional_dims(weight_matrix)
            self.previous_fractional_dims[name] = current_dims
            self.feature_forgetting_per_layer[name].append([0] * len(self.previous_fractional_dims.get(name, [])))

    def after_training(self, strategy, *args, **kwargs):
        for name, forgetting in self.feature_forgetting_per_layer.items():
            forgetting = list(map(list, zip(*forgetting)))
            plot_metric_over_time(
                forgetting,
                title=f"Feature Forgetting for {name}",
                label="F",
                save_path=os.path.join(self.results_dir, f"{name}_feature_forgetting.png"),
                show=False,
            )


__all__ = [
    "ToyFeatureForgettingPlugin",
]
