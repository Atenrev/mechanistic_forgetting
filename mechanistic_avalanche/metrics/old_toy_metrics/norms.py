import os
import torch

from avalanche.evaluation import PluginMetric
from avalanche.evaluation.metric_results import MetricValue
from avalanche.evaluation.metric_utils import get_metric_name
from avalanche.training.templates import SupervisedTemplate

from ...common.visual import plot_metric_over_time
from ...common.utils import compute_weight_matrix_column_norms


class NormsPlugin(PluginMetric):
    """
    A plugin that computes and tracks the norms of the weight matrix columns.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.reset()

    def reset(self):
        self.norms_per_layer = {}
        self.norm_changes_per_layer = {}  # Track changes between experiences
        self.experience_counter = 0

    def result(self):
        """
        Return the results of the plugin.
        """
        return self.norms_per_layer, self.norm_changes_per_layer

    @torch.no_grad()
    def compute_norms(self, model):
        """
        Compute the norms of the weight matrix columns at each MLP layer.
        """
        for name, parameter in model.named_parameters():
            if "W" in name:
                weight_matrix = parameter.data
                norms = compute_weight_matrix_column_norms(weight_matrix)
                self.norms_per_layer[name].append(norms)
                
                # Calculate change if not the first experience
                if self.experience_counter > 0 and len(self.norms_per_layer[name]) >= 2:
                    prev_norms = self.norms_per_layer[name][-2]
                    # Ensure both norm arrays are the same length for comparison
                    min_len = min(len(norms), len(prev_norms))
                    
                    # Track increases and decreases separately
                    increases = [max(0, norms[i] / (prev_norms[i] + 1e-8) - 1) for i in range(min_len)]
                    decreases = [max(0, prev_norms[i] / (norms[i] + 1e-8) - 1) for i in range(min_len)]
                    
                    self.norm_changes_per_layer[name].append((increases, decreases))

        if hasattr(model, "W"):
            name = "W_prop"
            weight_matrix = model.W.data
            norms = compute_weight_matrix_column_norms(weight_matrix)
            
            if name not in self.norms_per_layer:
                self.norms_per_layer[name] = []
                self.norm_changes_per_layer[name] = []

            self.norms_per_layer[name].append(norms)
            
            # Calculate change if not the first experience
            if self.experience_counter > 0 and len(self.norms_per_layer[name]) >= 2:
                prev_norms = self.norms_per_layer[name][-2]
                # Ensure both norm arrays are the same length for comparison
                min_len = min(len(norms), len(prev_norms))
                
                # Track increases and decreases separately
                increases = [max(0, norms[i] / (prev_norms[i] + 1e-8) - 1) for i in range(min_len)]
                decreases = [max(0, prev_norms[i] / (norms[i] + 1e-8) - 1) for i in range(min_len)]
                
                self.norm_changes_per_layer[name].append((increases, decreases))

    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model
        self.compute_norms(model)

    def before_training(self, strategy, *args, **kwargs):
        if self.experience_counter > 0:
            return

        model = strategy.model
        self.norms_per_layer = {}
        self.norm_changes_per_layer = {}
        
        for name, _ in model.named_parameters():
            if "W" in name:
                self.norms_per_layer[name] = []
                self.norm_changes_per_layer[name] = []

        if hasattr(model, "W"):
            self.norms_per_layer["W_prop"] = []
            self.norm_changes_per_layer["W_prop"] = []
            
        self.compute_norms(model)
        
    def after_eval(self, strategy: SupervisedTemplate):
        return self._package_result(strategy)

    def after_training(self, strategy, *args, **kwargs):
        # Plot the changes in norms over time with separate increases and decreases
        for name, changes in self.norm_changes_per_layer.items():
            if len(changes) > 0:
                # Separate increases and decreases
                increases = [change[0] for change in changes]
                decreases = [change[1] for change in changes]
                
                # Transform data for plotting
                increases = list(map(list, zip(*increases)))
                decreases = list(map(list, zip(*decreases)))
                
    def _package_result(self, strategy, minibatch=False):
        """
        Package the results as MetricValue objects.
        """
        plot_x_position = strategy.clock.train_iterations
        metrics = []

        # Report average norms for each layer
        for layer_name, norms_list in self.norms_per_layer.items():
            if norms_list:
                latest_norms = norms_list[-1]
                avg_norm = sum(latest_norms) / len(latest_norms)
                metric_name = get_metric_name(self, strategy,
                                          add_experience=False,
                                          add_task=True)
                metric_name = "/".join(metric_name.split("/")[1:])
                metric_full_name = f"{layer_name}_avg_norm/{metric_name}"
                metrics.append(
                    MetricValue(self, metric_full_name, avg_norm, plot_x_position)
                )
        
        # Report average norm increases and decreases for each layer
        for layer_name, changes_list in self.norm_changes_per_layer.items():
            if changes_list:
                latest_increases, latest_decreases = changes_list[-1]
                norms_list = self.norms_per_layer[layer_name]
                
                if norms_list:
                    total_norms = len(norms_list[-1])
                
                # Calculate average increases
                # avg_increase = sum(latest_increases) / total_norms if latest_increases else 0
                
                # Calculate average decreases
                avg_decrease = sum(latest_decreases) / total_norms if latest_decreases else 0
                
                metric_name = get_metric_name(self, strategy,
                                          add_experience=False,
                                          add_task=True)
                metric_name = "/".join(metric_name.split("/")[1:])
                
                # Add metrics for decreases
                metric_full_name_decrease = f"{layer_name}_avg_norm_decrease/{metric_name}"
                metrics.append(
                    MetricValue(self, metric_full_name_decrease, avg_decrease, plot_x_position)
                )
        
        # Log the average norm across all layers
        if self.norms_per_layer:
            metric_name = get_metric_name(self, strategy,
                                      add_experience=False,
                                      add_task=True)
            metric_name = "/".join(metric_name.split("/")[1:])
            
            avg_layer_norm = sum(
                sum(norms_list[-1]) / len(norms_list[-1]) 
                for norms_list in self.norms_per_layer.values()
            ) / len(self.norms_per_layer)
            
            metrics.append(
                MetricValue(self, f"average_norm/{metric_name}", avg_layer_norm, plot_x_position)
            )
            
        # Log the average norm increases and decreases across all layers
        if self.norm_changes_per_layer and any(changes for changes in self.norm_changes_per_layer.values()):
            layers_with_changes = [layer for layer, changes in self.norm_changes_per_layer.items() if changes]
            if layers_with_changes:
                metric_name = get_metric_name(self, strategy,
                                          add_experience=False,
                                          add_task=True)
                metric_name = "/".join(metric_name.split("/")[1:])
                
                # Calculate average decreases across all layers
                avg_layer_norm_decrease = sum(
                    sum(changes[-1][1]) / len(changes[-1][1]) if changes[-1][1] else 0
                    for layer, changes in self.norm_changes_per_layer.items() if changes
                ) / len(layers_with_changes)
                
                # Add metrics for average decreases
                metrics.append(
                    MetricValue(self, f"average_norm_decrease/{metric_name}", avg_layer_norm_decrease, plot_x_position)
                )
        
        return metrics

    def __str__(self):
        """
        Specify the name of your metric.
        """
        return "NormsPlugin"


__all__ = [
    "NormsPlugin",
]
