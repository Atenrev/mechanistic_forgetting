import os
import torch
from avalanche.evaluation import PluginMetric
from avalanche.evaluation.metric_results import MetricValue
from avalanche.evaluation.metric_utils import get_metric_name
from avalanche.training.templates import SupervisedTemplate
from ...common.visual import plot_metric_over_time
from ...common.utils import compute_neurons_drift


class NeuronsDriftPlugin(PluginMetric):
    """
    A plugin that computes and tracks the neuron drift metric per layer.
    This shows how neurons (rows of weight matrices) change their directions across experiences.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.reset()

    def reset(self):
        self.neurons_drift_per_layer = {}
        self.previous_weight_matrices = {}
        self.experience_counter = 0

    def result(self):
        """
        Return the results of the plugin.
        """
        return self.neurons_drift_per_layer

    @torch.no_grad()
    def compute_neurons_drift_metric(self, model):
        """
        Compute the neurons drift metric for each layer between current
        and previous weight matrices.
        """
        for name, parameter in model.named_parameters():
            if "W" in name:
                current_weight_matrix = parameter.data
                if name in self.previous_weight_matrices:
                    drift = compute_neurons_drift(
                        self.previous_weight_matrices[name], current_weight_matrix
                    )
                    self.neurons_drift_per_layer[name].append(drift)
                self.previous_weight_matrices[name] = current_weight_matrix.clone()

    def after_training_exp(self, strategy, **kwargs):
        if self.experience_counter > 0:
            model = strategy.model
            self.compute_neurons_drift_metric(model)
        
        self.experience_counter += 1

    def before_training(self, strategy, *args, **kwargs):
        if self.experience_counter > 0:
            return

        model = strategy.model
        self.neurons_drift_per_layer = {}
        self.previous_weight_matrices = {}
        
        for name, parameter in model.named_parameters():
            if "W" in name:
                # Initialize previous weight matrices for the first experience
                # The first experience will have a neurons drift of 0
                weight_matrix = parameter.data
                self.previous_weight_matrices[name] = weight_matrix.clone()
                self.neurons_drift_per_layer[name] = [0]

    def after_eval(self, strategy: SupervisedTemplate):
        return self._package_result(strategy)

    def after_training(self, strategy, *args, **kwargs):
        for name, drift in self.neurons_drift_per_layer.items():
            plot_metric_over_time(
                [drift],
                title=f"Neurons Drift for {name}",
                label="Neurons Drift",
                save_path=os.path.join(self.results_dir, f"{name}_neurons_drift.png"),
                show=False,
            )

    def _package_result(self, strategy, minibatch=False):
        """
        Package the results as MetricValue objects.
        """
        plot_x_position = strategy.clock.train_iterations
        metrics = []

        for layer_name, drifts in self.neurons_drift_per_layer.items():
            if drifts:
                drift_value = drifts[-1]
                metric_name = get_metric_name(self, strategy,
                                          add_experience=False,
                                          add_task=True)
                metric_name = "/".join(metric_name.split("/")[1:])
                metric_full_name = f"{layer_name}_neurons_drift/{metric_name}"
                metrics.append(
                    MetricValue(self, metric_full_name, drift_value, plot_x_position)
                )
        
        # Log the average drift across all layers
        metric_name = get_metric_name(self, strategy,
                                      add_experience=False,
                                      add_task=True)
        metric_name = "/".join(metric_name.split("/")[1:])
        if self.neurons_drift_per_layer:
            avg_drift = sum(
                drifts[-1] for drifts in self.neurons_drift_per_layer.values()
            ) / len(self.neurons_drift_per_layer)
            metrics.append(
                MetricValue(self, f"average_neurons_drift/{metric_name}", avg_drift, plot_x_position)
            )
            
        return metrics

    def __str__(self):
        """
        Specify the name of your metric.
        """
        return "NeuronsDriftPlugin"


__all__ = [
    "NeuronsDriftPlugin",
]
