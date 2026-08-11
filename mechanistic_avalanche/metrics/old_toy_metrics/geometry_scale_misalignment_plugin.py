import os
import torch
from avalanche.evaluation import PluginMetric
from avalanche.evaluation.metric_results import MetricValue
from avalanche.evaluation.metric_utils import get_metric_name
from avalanche.training.templates import SupervisedTemplate
from ...common.utils import compute_geometry_scale_misalignment


class GeometryScaleMisalignmentPlugin(PluginMetric):
    """
    A plugin that computes and tracks the geometry scale misalignment metric per layer.
    This shows how the scale (norm) of feature directions changes across experiences.
    """

    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.reset()

    def reset(self):
        self.geometry_scale_misalignment_per_layer = {}
        self.previous_weight_matrices = {}
        self.experience_counter = 0

    def result(self):
        """
        Return the results of the plugin.
        """
        return self.geometry_scale_misalignment_per_layer

    @torch.no_grad()
    def compute_geometry_scale_misalignment_metric(self, model):
        """
        Compute the geometry scale misalignment metric for each layer between current
        and previous weight matrices.
        """
        for name, parameter in model.named_parameters():
            if "W" in name:
                current_weight_matrix = parameter.data
                if name in self.previous_weight_matrices:
                    scale_misalignment = compute_geometry_scale_misalignment(
                        self.previous_weight_matrices[name], current_weight_matrix
                    )
                    self.geometry_scale_misalignment_per_layer[name].append(scale_misalignment)
                self.previous_weight_matrices[name] = current_weight_matrix.clone()

    def after_training_exp(self, strategy, **kwargs):
        if self.experience_counter > 0:
            model = strategy.model
            self.compute_geometry_scale_misalignment_metric(model)
        
        self.experience_counter += 1

    def before_training(self, strategy, *args, **kwargs):
        if self.experience_counter > 0:
            return

        model = strategy.model
        self.geometry_scale_misalignment_per_layer = {}
        self.previous_weight_matrices = {}
        
        for name, parameter in model.named_parameters():
            if "W" in name:
                # Initialize previous weight matrices for the first experience
                # The first experience will have a geometry scale misalignment of 0
                weight_matrix = parameter.data
                self.previous_weight_matrices[name] = weight_matrix.clone()
                self.geometry_scale_misalignment_per_layer[name] = [0]

    def after_eval(self, strategy: SupervisedTemplate):
        return self._package_result(strategy)

    def _package_result(self, strategy, minibatch=False):
        """
        Package the results as MetricValue objects.
        """
        plot_x_position = strategy.clock.train_iterations
        metrics = []

        for layer_name, misalignments in self.geometry_scale_misalignment_per_layer.items():
            if misalignments:
                misalignment_value = misalignments[-1]
                metric_name = get_metric_name(self, strategy,
                                          add_experience=False,
                                          add_task=True)
                metric_name = "/".join(metric_name.split("/")[1:])
                metric_full_name = f"{layer_name}_geometry_scale_misalignment/{metric_name}"
                metrics.append(
                    MetricValue(self, metric_full_name, misalignment_value, plot_x_position)
                )
        
        # Log the average misalignment across all layers
        metric_name = get_metric_name(self, strategy,
                                      add_experience=False,
                                      add_task=True)
        metric_name = "/".join(metric_name.split("/")[1:])
        if self.geometry_scale_misalignment_per_layer:
            avg_misalignment = sum(
                misalignments[-1] for misalignments in self.geometry_scale_misalignment_per_layer.values()
            ) / len(self.geometry_scale_misalignment_per_layer)
            metrics.append(
                MetricValue(self, f"average_geometry_scale_misalignment/{metric_name}", avg_misalignment, plot_x_position)
            )
            
        return metrics

    def __str__(self):
        """
        Specify the name of your metric.
        """
        return "GeometryScaleMisalignmentPlugin"


__all__ = [
    "GeometryScaleMisalignmentPlugin",
]
