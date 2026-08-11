import os
import torch
from torch import nn
from avalanche.core import SupervisedPlugin
from ...common.visual import plot_metric_over_time


class BiasPlugin(SupervisedPlugin):
    """
    A plugin that computes and tracks the biases of the layers in the model.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.biases_over_time = []
        self.experience_counter = 0

    @torch.no_grad()
    def compute_biases(self, model):
        """
        Compute the biases of the layers in the model.
        """
        named_modules = dict(model.named_modules())
        # for name, module in named_modules.items():
        #     if hasattr(module, 'bias') and module.bias is not None:
        #         bias = module.bias.data
        #         self.biases_per_layer[name].append(bias.cpu().numpy())
        if hasattr(model, "b_final"):
            self.biases_per_layer["b_final"].append(model.b_final.data.cpu().numpy())

    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model
        self.compute_biases(model)

    def before_training(self, strategy, *args, **kwargs):
        if self.experience_counter > 0:
            return

        model = strategy.model
        named_modules = dict(model.named_modules())
        # self.biases_per_layer = {
        #     name: [] for name, module in named_modules.items() if hasattr(module, 'bias') and module.bias is not None
        # }
        self.biases_per_layer = {}
        if hasattr(model, "b_final"):
            self.biases_per_layer["b_final"] = []
        self.compute_biases(model)

    def after_training(self, strategy, *args, **kwargs):
        for name, biases in self.biases_per_layer.items():
            biases = list(map(list, zip(*biases)))
            plot_metric_over_time(
                biases,
                title=f"Biases for {name}",
                label="Bias",
                save_path=os.path.join(self.results_dir, f"{name}_biases.png"),
                show=False,
            )


__all__ = [
    "BiasPlugin",
]
