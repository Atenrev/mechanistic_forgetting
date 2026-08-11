import os
import torch
import torch.nn as nn

from typing import List, Tuple, Dict, Any
from copy import deepcopy
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset

from avalanche.evaluation import PluginMetric
from avalanche.evaluation.metric_results import MetricValue
from avalanche.evaluation.metric_utils import get_metric_name

from .crosscoder import Crosscoder
from .trainer import CrosscoderTrainer
from .utils import (
    get_backbone,
    compute_decoder_analysis,
    ablation_feature_importance,
    compute_feature_fading,
    compute_feature_rotation,
    compute_relative_interference,
)


class FeatureForgettingPlugin(PluginMetric):
    """
    A plugin that computes and tracks the feature forgetting metric per layer.
    """

    results_dir: str
    activations: List[torch.Tensor]
    models: List[torch.nn.Module]
    cc_bs: int
    cc_features: int
    cc_epochs: int
    cc_lr: float
    cc_l1_coeff: float
    cc_resample_steps: int

    def __init__(
        self,
        results_dir: str = "results",
        cc_bs: int = 1024,
        cc_features: int = 4092,
        cc_epochs: int = 40,
        cc_lr: float = 0.00234,
        cc_l1_coeff: float = 0.0107,
        cc_resample_steps: int = 0
    ) -> None:
        self.results_dir = results_dir
        os.makedirs(self.results_dir, exist_ok=True)
        self.activations: List[torch.Tensor] = []
        self.models: List[torch.nn.Module] = []

        self.results = None

        self.cc_bs: int = cc_bs
        self.cc_features: int = cc_features
        self.cc_epochs: int = cc_epochs
        self.cc_lr: float = cc_lr
        self.cc_l1_coeff: float = cc_l1_coeff
        self.cc_resample_steps: int = cc_resample_steps

    def reset(self):
        self.results = None

    def result(self):
        return self.results

    def __str__(self) -> str:
        return "FeatureForgettingPlugin"

    def get_activations(self, model: torch.nn.Module, dataloaders: List[DataLoader]) -> torch.Tensor:
        """
        Get activations from the model for the given dataloader.
        """
        activations: List[torch.Tensor] = []
        device = next(model.parameters()).device

        # Extract backbone of the model (up until the last layer)
        backbone, _ = get_backbone(model, last_layer_idx=-1)
        backbone.eval()

        with torch.no_grad():
            for dataloader in tqdm(dataloaders):
                for mbatch in dataloader:
                    inputs = mbatch[0]
                    inputs = inputs.to(device)
                    acts = backbone(inputs)
                    activations.append(acts.cpu())

        return torch.cat(activations, dim=0)

    def train_crosscoder(self, strategy: Any) -> Tuple[Crosscoder, DataLoader]:
        # Create dataloader for the activations of the current and first experience (for now, TODO more)
        acts_a = self.activations[0]
        acts_b = self.activations[-1]
        dataset = TensorDataset(acts_a, acts_b)
        dataloader = DataLoader(dataset, batch_size=self.cc_bs, shuffle=True)

        # Create crosscoder model
        input_dim = acts_a.shape[1]
        crosscoder = Crosscoder(
            input_dim_a=input_dim,
            input_dim_b=input_dim,
            n_features=self.cc_features
        )

        # Temporarily move strategy model to CPU to avoid GPU memory issues
        strategy.model = strategy.model.to("cpu")

        crosscoder = crosscoder.to(strategy.device)

        # Train the crosscoder
        print(
            f"Training Crosscoder to compare activations of experiences 0 and {strategy.experience.current_experience}")
        trainer = CrosscoderTrainer(
            crosscoder, dataloader, device=strategy.device,
            epochs=self.cc_epochs, lr=self.cc_lr,
            l1_coeff=self.cc_l1_coeff, resample_steps=self.cc_resample_steps)
        trainer.train()

        # Move strategy model back to the original device
        strategy.model = strategy.model.to(strategy.device)

        return crosscoder, dataloader

    def compute_metrics(
        self,
        crosscoder: Crosscoder,
        acts_dataloader: DataLoader,
        initial_dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device
    ) -> Dict[str, Any]:
        model_a = self.models[0]
        model_b = self.models[-1]

        print(
            f"Computing feature forgetting metrics for experiences 0 and {len(self.models) - 1}")
        decoder_analysis = compute_decoder_analysis(
            crosscoder, acts_dataloader)

        # print("Computing feature importances...")
        importances = ablation_feature_importance(
            crosscoder, model_a, model_b,
            initial_dataloader, criterion, device=device)
        topk = 100
        # importances = None
        # topk = None

        print("Computing feature fading, rotation and relative interference...")
        feature_fading, _, _ = compute_feature_fading(
            decoder_analysis['relative_norms'],
            importances=importances
        )

        feature_rotation, _ = compute_feature_rotation(
            decoder_analysis['cosine_similarities'],
            importances=importances,
            relative_norms=decoder_analysis['relative_norms']
        )

        _, _, relative_interference = compute_relative_interference(
            crosscoder, 
            importances=importances, 
            topk=topk,
            relative_norms=decoder_analysis['relative_norms']
        )

        return {
            "feature_fading": feature_fading,
            "feature_rotation": feature_rotation,
            "relative_interference": relative_interference,
        }

    def after_training_exp(self, strategy: Any, **kwargs: Any) -> None:
        model = strategy.model
        model.eval()

        # Get the dataloader for all experiences
        benchmark = strategy.experience.origin_stream.benchmark
        train_dataloaders = [exp.dataset for exp in benchmark.train_stream]
        train_dataloaders = [
            DataLoader(ds, batch_size=strategy.train_mb_size, shuffle=False) for ds in train_dataloaders
        ]
        test_dataloaders = [exp.dataset for exp in benchmark.test_stream]
        test_dataloaders = [
            DataLoader(ds, batch_size=strategy.train_mb_size, shuffle=False) for ds in test_dataloaders
        ]

        # Get activations for all experiences
        print(
            f"Collecting activations for experience {strategy.experience.current_experience}")
        activations = self.get_activations(model, train_dataloaders)
        self.activations.append(activations)
        self.models.append(deepcopy(model).to("cpu"))

        if strategy.experience.current_experience == 0:
            return

        # Train crosscoder on the activations
        crosscoder, acts_dataloader = self.train_crosscoder(strategy)
        crosscoder.eval()

        # Compute metrics
        initial_dataloader = test_dataloaders[0]
        criterion = strategy._criterion
        self.results = self.compute_metrics(
            crosscoder, acts_dataloader, initial_dataloader,
            criterion, device=strategy.device)

    def after_eval(self, strategy: Any):
        return self._package_result(strategy)

    def _package_result(self, strategy: Any, minibatch: bool = False):
        if self.results is None:
            results = {
                "feature_fading": 0.0,
                "feature_rotation": 0.0,
                "relative_interference": 0.0,
            }
        else:
            results = self.results

        plot_x_position = strategy.clock.train_iterations
        metrics = []
        metric_basename = get_metric_name(self, strategy,
                                          add_experience=False,
                                          add_task=True)
        metric_basename = "/".join(metric_basename.split("/")[1:])

        for metric_name, value in results.items():
            metric_name = f"{metric_name}/{metric_basename}"
            metrics.append(
                MetricValue(self, metric_name, value, plot_x_position)
            )

        return metrics


__all__ = [
    "FeatureForgettingPlugin",
]
