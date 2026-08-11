import os
import torch

from avalanche.training.templates import SupervisedTemplate
from avalanche.evaluation import PluginMetric
from avalanche.evaluation.metric_results import MetricValue
from avalanche.evaluation.metric_utils import get_metric_name

from ...common.utils import compute_interference_metric


class InterferencePlugin(PluginMetric):
    """
    A plugin that computes and tracks the interference metric.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.reset()

    def reset(self):
        self.interference_per_layer = {}
        self.interference_changes_per_layer = {}  # Track changes between experiences
        self.experience_counter = 0

    def result(self):
        """
        Return the results of the plugin.
        """
        return self.interference_per_layer, self.interference_changes_per_layer

    @torch.no_grad()
    def compute_interference(self, model):
        """
        Compute the interference metric based on the weight matrix.
        """
        for name, parameter in model.named_parameters():
            if "W" in name:
                weight_matrix = parameter.data
                positive, negative, combined = compute_interference_metric(weight_matrix)
                self.interference_per_layer[name].append((positive, negative, combined))
                
                # Calculate change if not the first experience
                if self.experience_counter > 0 and len(self.interference_per_layer[name]) >= 2:
                    prev_positive, prev_negative, prev_combined = self.interference_per_layer[name][-2]
                    
                    # Calculate increases only for each type
                    pos_increase = max(0, positive - prev_positive)
                    neg_increase = max(0, negative - prev_negative)
                    combined_increase = max(0, combined - prev_combined)
                    
                    # Store the changes
                    self.interference_changes_per_layer[name].append((
                        pos_increase,
                        neg_increase,
                        combined_increase
                    ))

        if hasattr(model, "W"):
            name = "W_prop"
            weight_matrix = model.W.data
            positive, negative, combined = compute_interference_metric(weight_matrix)

            if name not in self.interference_per_layer:
                self.interference_per_layer[name] = []
                self.interference_changes_per_layer[name] = []

            self.interference_per_layer[name].append((positive, negative, combined))
            
            # Calculate change if not the first experience
            if self.experience_counter > 0 and len(self.interference_per_layer[name]) >= 2:
                prev_positive, prev_negative, prev_combined = self.interference_per_layer[name][-2]
                
                # Calculate increases only for each type
                pos_increase = max(0, positive - prev_positive)
                neg_increase = max(0, negative - prev_negative)
                combined_increase = max(0, combined - prev_combined)
                
                # Store the changes
                self.interference_changes_per_layer[name].append((
                    pos_increase,
                    neg_increase,
                    combined_increase
                ))

    def before_training(self, strategy, *args, **kwargs):
        if self.experience_counter > 0:
            return

        model = strategy.model
        self.interference_per_layer = {}
        self.interference_changes_per_layer = {}
        
        for name, _ in model.named_parameters():
            if "W" in name:
                self.interference_per_layer[name] = []
                self.interference_changes_per_layer[name] = []

        if hasattr(model, "W"):
            self.interference_per_layer["W_prop"] = []
            self.interference_changes_per_layer["W_prop"] = []
                
        self.compute_interference(model)

    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model
        self.compute_interference(model)
    
    def after_eval(self, strategy: SupervisedTemplate):
        return self._package_result(strategy)

    def _package_result(self, strategy, minibatch=False):
        """
        Package the results as MetricValue objects.
        """
        plot_x_position = strategy.clock.train_iterations
        metrics = []

        for layer_name, interferences in self.interference_per_layer.items():
            if interferences:
                positive, negative, combined = interferences[-1]
                for interference_type, value in zip(
                    ["positive", "negative", "combined"], [positive, negative, combined]
                ):
                    metric_name = get_metric_name(self, strategy,
                                              add_experience=False,
                                              add_task=True)
                    metric_name = "/".join(metric_name.split("/")[1:])
                    metric_full_name = f"{layer_name}_{interference_type}_interference/{metric_name}"
                    metrics.append(
                        MetricValue(self, metric_full_name, value, plot_x_position)
                    )
        
        # Add metrics for interference changes with only increases
        for layer_name, changes in self.interference_changes_per_layer.items():
            if changes:
                pos_increase, neg_increase, combined_increase = changes[-1]
                
                change_types = [
                    "positive_increase",
                    "negative_increase",
                    "combined_increase"
                ]
                values = [pos_increase, neg_increase, combined_increase]
                
                for change_type, value in zip(change_types, values):
                    metric_name = get_metric_name(self, strategy,
                                              add_experience=False,
                                              add_task=True)
                    metric_name = "/".join(metric_name.split("/")[1:])
                    metric_full_name = f"{layer_name}_{change_type}_interference/{metric_name}"
                    metrics.append(
                        MetricValue(self, metric_full_name, value, plot_x_position)
                    )
        
        # Log the average interference across all layers
        metric_name = get_metric_name(self, strategy,
                                      add_experience=False,
                                      add_task=True)
        metric_name = "/".join(metric_name.split("/")[1:])
        avg_positive = sum(
            interferences[-1][0] for interferences in self.interference_per_layer.values()
        ) / len(self.interference_per_layer)
        avg_negative = sum(
            interferences[-1][1] for interferences in self.interference_per_layer.values()
        ) / len(self.interference_per_layer)
        avg_combined = sum(
            interferences[-1][2] for interferences in self.interference_per_layer.values()
        ) / len(self.interference_per_layer)
        metrics.append(
            MetricValue(self, f"average_positive_interference/{metric_name}", avg_positive, plot_x_position)
        )
        metrics.append(
            MetricValue(self, f"average_negative_interference/{metric_name}", avg_negative, plot_x_position)
        )
        metrics.append(
            MetricValue(self, f"average_combined_interference/{metric_name}", avg_combined, plot_x_position)
        )
        
        # Add average changes metrics with only increases
        if any(changes for changes in self.interference_changes_per_layer.values()):
            layers_with_changes = [layer for layer, changes in self.interference_changes_per_layer.items() if changes]
            if layers_with_changes:
                # Calculate averages for increases only
                avg_pos_increase = sum(
                    changes[-1][0] for layer, changes in self.interference_changes_per_layer.items() if changes
                ) / len(layers_with_changes)
                avg_neg_increase = sum(
                    changes[-1][1] for layer, changes in self.interference_changes_per_layer.items() if changes
                ) / len(layers_with_changes)
                avg_combined_increase = sum(
                    changes[-1][2] for layer, changes in self.interference_changes_per_layer.items() if changes
                ) / len(layers_with_changes)
                
                # Create metrics for all average increases
                metrics.append(
                    MetricValue(self, f"average_positive_increase_interference/{metric_name}", avg_pos_increase, plot_x_position)
                )
                metrics.append(
                    MetricValue(self, f"average_negative_increase_interference/{metric_name}", avg_neg_increase, plot_x_position)
                )
                metrics.append(
                    MetricValue(self, f"average_combined_increase_interference/{metric_name}", avg_combined_increase, plot_x_position)
                )
            
        return metrics

    def __str__(self):
        """
        Specify the name of your metric.
        """
        return "InterferencePlugin"


__all__ = [
    "InterferencePlugin",
]
