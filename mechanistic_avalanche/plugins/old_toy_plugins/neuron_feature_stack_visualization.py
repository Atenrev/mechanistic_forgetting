import os
import torch
from avalanche.core import SupervisedPlugin
from ...common.visual import plot_neuron_feature_stack


class NeuronFeatureStackVisualizationPlugin(SupervisedPlugin):
    """
    A plugin that visualizes neuron feature stack after each experience and stores the plot.
    This plugin visualizes how each neuron in a layer combines the features by creating
    a stacked bar chart visualization.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.experience_counter = 0

    @torch.no_grad()
    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model

        # Process linear layers
        # for name, module in model.named_modules():
        #     if isinstance(module, torch.nn.Linear):
        #         weight_matrix = module.weight.data.cpu().numpy()
        #         feature_names = [f"F{i}" for i in range(weight_matrix.shape[1])]
                
        #         save_path = os.path.join(
        #             self.results_dir, 
        #             f"{name}_neuron_feature_stack_exp_{self.experience_counter}.png"
        #         )
                
        #         # Plot and save the visualization
        #         plot_neuron_feature_stack(
        #             weight_matrix, 
        #             feature_names=feature_names,
        #             figsize=(12, 6),
        #             left_title=f"Layer: {name}",
        #             save_path=save_path,
        #             show=False
        #         )
        
        # Process named W parameters (for custom models)
        for name, parameter in model.named_parameters():
            if "W" in name and len(parameter.shape) == 2:
                weight_matrix = parameter.data.cpu().numpy()
                feature_names = [f"F{i}" for i in range(weight_matrix.shape[1])]
                
                save_path = os.path.join(
                    self.results_dir, 
                    f"{name}_neuron_feature_stack_exp_{self.experience_counter}.png"
                )
                
                # Plot and save the visualization
                plot_neuron_feature_stack(
                    weight_matrix, 
                    feature_names=feature_names,
                    figsize=(12, 6),
                    left_title=f"Parameter: {name}",
                    save_path=save_path,
                    show=False
                )


__all__ = [
    "NeuronFeatureStackVisualizationPlugin",
]
