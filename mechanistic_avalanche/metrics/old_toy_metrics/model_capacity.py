import os
import torch
from avalanche.evaluation import PluginMetric
from avalanche.evaluation.metric_results import MetricValue
from avalanche.evaluation.metric_utils import get_metric_name
from avalanche.training.templates import SupervisedTemplate
from ...common.visual import plot_metric_over_time
from ...common.utils import compute_capacity


class ModelCapacityPlugin(PluginMetric):
    """
    A plugin that computes and tracks the model capacity.
    """

    def __init__(self, results_dir: str = "results", track_every: int = 5):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.track_every = track_every
        self.iteration_counter = 0
        self.reset()

    def reset(self):
        self.capacity_per_layer = {}
        self.experience_counter = 0
        self.iteration_counter = 0

    def result(self):
        return self.capacity_per_layer

    @torch.no_grad()
    def compute_capacity(self, model):
        """
        Compute the model capacity based on the weight matrix.
        """

        for name, parameter in model.named_parameters():
            if "W" in name:
                weight_matrix = parameter.data
                capacity = compute_capacity(weight_matrix)
                self.capacity_per_layer[name].append(capacity)

        if hasattr(model, "W"):
            name = "W_prop"
            weight_matrix = model.W.data
            if name not in self.capacity_per_layer:
                self.capacity_per_layer[name] = []
            capacity = compute_capacity(weight_matrix)
            self.capacity_per_layer[name].append(capacity)

    def after_training_iteration(self, strategy: SupervisedTemplate):
        self.iteration_counter += 1
        if self.iteration_counter % self.track_every == 0:
            self.compute_capacity(strategy.model)
            metrics = self._package_result(strategy, minibatch=True)
            for _, capacities in self.capacity_per_layer.items():
                capacities.pop()
            return metrics

    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model
        self.compute_capacity(model)

    def before_training(self, strategy, *args, **kwargs):
        if self.experience_counter > 0:
            return

        model = strategy.model
        self.capacity_per_layer = {}

        for name, _ in model.named_parameters():
            if "W" in name:
                self.capacity_per_layer[name] = []

        if hasattr(model, "W"):
            self.capacity_per_layer["W_prop"] = []

        self.compute_capacity(model)

    def after_eval(self, strategy: SupervisedTemplate):
        return self._package_result(strategy)

    def after_training(self, strategy, *args, **kwargs):
        for name, capacities in self.capacity_per_layer.items():
            plot_metric_over_time(
                [capacities],
                title=f"Model Capacity for {name}",
                label="Capacity",
                save_path=os.path.join(self.results_dir, f"{name}_capacity.png"),
                show=False,
            )

    def _package_result(self, strategy, minibatch=False):
        plot_x_position = strategy.clock.train_iterations
        metrics = []
        for layer_name, capacities_list in self.capacity_per_layer.items():
            if capacities_list:
                latest_capacity = capacities_list[-1]
                metric_name = get_metric_name(self, strategy, add_experience=False, add_task=True)
                metric_name = "/".join(metric_name.split("/")[1:])
                metric_full_name = f"{layer_name}_capacity/{metric_name}"
                metrics.append(
                    MetricValue(self, metric_full_name, latest_capacity, plot_x_position)
                )
        # Log the average capacity across all layers
        if self.capacity_per_layer:
            metric_name = get_metric_name(self, strategy, add_experience=False, add_task=True)
            metric_name = "/".join(metric_name.split("/")[1:])
            avg_layer_capacity = sum(
                capacities_list[-1]
                for capacities_list in self.capacity_per_layer.values()
            ) / len(self.capacity_per_layer)
            metrics.append(
                MetricValue(self, f"average_capacity/{metric_name}", avg_layer_capacity, plot_x_position)
            )
        return metrics

    def __str__(self):
        return "ModelCapacityPlugin"


__all__ = [
    "ModelCapacityPlugin",
]
