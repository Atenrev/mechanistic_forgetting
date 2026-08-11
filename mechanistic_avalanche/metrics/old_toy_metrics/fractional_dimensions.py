import os
from avalanche.training.templates import SupervisedTemplate
import torch

from PIL import Image
from torch import nn
from avalanche.evaluation import PluginMetric
from avalanche.evaluation.metric_results import MetricValue
from avalanche.evaluation.metric_utils import get_metric_name

from ...common.visual import plot_metric_over_time, plot_bars
from ...common.utils import compute_fractional_dims


class FractionalDimensionsPlugin(PluginMetric):
    """
    A plugin that computes the fractional dimensions of the weight matrix
    """

    def __init__(self, results_dir: str = "results", track_every: int = 5):
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.iteration_counter = 0
        self.track_every = track_every
        self.reset()
        
    def reset(self):
        super().reset()
        self.fractional_dimensions_per_layer = {}
        self.experience_counter = 0
        
    def result(self):
        """
        Return the results of the plugin.
        """
        return self.fractional_dimensions_per_layer

    @torch.no_grad()
    def compute_fractional_dimensions(self, model):
        """
        Compute the fractional dimensions of the weight matrix at each MLP layer.

        We'll define the dimensionality of the ith feature, Di, as:
        D_i = \frac{(W_i \cdot W_i)^2}{\sum_j{(W_i \cdot W_j)^2}}.
        """ 
        for name, parameter in model.named_parameters():
            if "W" in name:
                weight_matrix = parameter.data
                fractional_dimensions = compute_fractional_dims(weight_matrix)
                fractional_dimensions = [x.item() for x in fractional_dimensions]
                self.fractional_dimensions_per_layer[name].append(fractional_dimensions)
                
        if hasattr(model, "W"):
            weight_matrix = model.W.data
            fractional_dimensions = compute_fractional_dims(weight_matrix)
            fractional_dimensions = [x.item() for x in fractional_dimensions]
            self.fractional_dimensions_per_layer["W_prop"].append(fractional_dimensions)
            
    def after_training_iteration(self, strategy: SupervisedTemplate):
        self.iteration_counter += 1
        
        if self.iteration_counter % self.track_every == 0:
            # Temporarly compute the fractional dimensions
            self.compute_fractional_dimensions(strategy.model)
            metrics = self._package_result(strategy, minibatch=True)
            # And pop the last one
            for _, frac_dims in self.fractional_dimensions_per_layer.items():
                frac_dims.pop()
            return metrics

    def after_training_exp(self, strategy, **kwargs):
        self.experience_counter += 1
        model = strategy.model
        self.compute_fractional_dimensions(model)
        
    def after_eval(self, strategy: SupervisedTemplate):
        """
        This method is called after each evaluation.
        """
        return self._package_result(strategy)
        
    def before_training(self, strategy, *args, **kwargs):
        if self.experience_counter > 0:
            return
        
        model = strategy.model
        self.fractional_dimensions_per_layer = {}
        
        for name, _ in model.named_parameters():
            if "W" in name:
                self.fractional_dimensions_per_layer[name] = []
                
        if hasattr(model, "W"):
            self.fractional_dimensions_per_layer["W_prop"] = []
            
        self.compute_fractional_dimensions(model)   
            
    def _package_result(self, strategy, minibatch=False):
        """Taken from `GenericPluginMetric`, check that class out!"""
        plot_x_position = strategy.clock.train_iterations
        model = strategy.model
        named_parameters = dict(model.named_parameters())
        
        if hasattr(model, "W"):
            named_parameters["W_prop"] = model.W
        
        metrics = []
        feature_forgetting = {}
        for layer_name, frac_dims in self.fractional_dimensions_per_layer.items():
            frac_dims_current = frac_dims[-1]
            
            # Compute feature forgetting
            if len(frac_dims) > 1 and self.experience_counter > 1:
                frac_dims_previous = frac_dims[-2]
                forgetting = sum(
                    max(0, prev - curr) 
                    for prev, curr in zip(frac_dims_previous, frac_dims_current)
                )
                forgetting /= named_parameters[layer_name].data.shape[0]
                feature_forgetting[layer_name] = forgetting
            else:
                feature_forgetting[layer_name] = 0  # No forgetting for the first experience
            
            # Log fractional dimensions
            # for i, val in enumerate(frac_dims_current):
            #     metric_value = val 
            #     metric_name = get_metric_name(self, strategy,
            #                                   add_experience=False,
            #                                   add_task=True)
            #     metric_name = "/".join(metric_name.split("/")[1:])
            #     metric_name = f"{layer_name}_fractional_dim_{i}/{metric_name}"
            #     metrics.append(MetricValue(self, metric_name, metric_value,
            #                     plot_x_position))
            
            # Log feature forgetting
            metric_name = get_metric_name(self, strategy,
                                              add_experience=False,
                                              add_task=True)
            metric_name = "/".join(metric_name.split("/")[1:])
            metric_name = f"{layer_name}_feature_forgetting/{metric_name}"
            metrics.append(MetricValue(self, metric_name, feature_forgetting[layer_name], plot_x_position))
            
        # Log the average feature forgetting
        avg_feature_forgetting = sum(feature_forgetting.values()) / len(feature_forgetting)
        metric_name = get_metric_name(self, strategy,
                                      add_experience=False,
                                      add_task=True)
        metric_name = "/".join(metric_name.split("/")[1:])
        metric_name = f"average_feature_forgetting/{metric_name}"
        metrics.append(MetricValue(self, metric_name, avg_feature_forgetting, plot_x_position))
        
        return metrics

    def __str__(self):
        """
        Here you can specify the name of your metric
        """
        return "Fractional Dimensions"
    

__all__ = [
    "FractionalDimensionsPlugin",
]