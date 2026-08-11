"""
Crosscoder training and analysis utilities.

This package provides utilities for training crosscoders/SAEs on model activations
from continual learning experiments and analyzing the results.

Modules:
    - activations: Extract activations from ViT model checkpoints
    - analysis: Metrics evolution analysis across seeds
    - cli: Command-line interface utilities
    - data: DataLoader creation utilities
    - metrics: Compute evolution metrics (capacities, gammas, norms, etc.)
    - sae: SAE model creation and training
    - statistics: Compute importance, betas, and variances
    - stats_runner: Orchestrate statistics computation
    - trainer: SAE training orchestration
    - utils: Plotting and utility functions
"""

from .activations import ActivationExtractor
from .analysis import AnalysisRunner
from .cli import (
    add_common_args,
    add_sae_args,
    add_analysis_args,
    add_plot_args,
    run_training,
    run_statistics,
    run_analysis,
    run_plotting,
)
from .data import create_full_dataloader
from .metrics import (
    compute_capacities_evolution,
    compute_capacities_norm_evolution,
    compute_norms_evolution,
    compute_cossim_evolution,
    compute_gammas_evolution,
    compute_betas_evolution,
    compute_capacity_gamma_evolution,
    compute_activation_variance_evolution,
    select_top_features,
)
from .sae import create_sae, train_sae_model, compute_codes, save_sae_checkpoint
from .statistics import StatisticsComputer, compute_betas
from .stats_runner import StatisticsRunner
from .trainer import CrosscoderTrainer
from .utils import plot_task_metrics

__all__ = [
    # Orchestration
    "CrosscoderTrainer",
    "StatisticsRunner",
    "AnalysisRunner",
    # CLI utilities
    "add_common_args",
    "add_sae_args",
    "add_analysis_args",
    "add_plot_args",
    "run_training",
    "run_statistics",
    "run_analysis",
    "run_plotting",
    # Activation extraction
    "ActivationExtractor",
    # Data loading
    "create_full_dataloader",
    # Metrics
    "compute_capacities_evolution",
    "compute_capacities_norm_evolution",
    "compute_norms_evolution",
    "compute_cossim_evolution",
    "compute_gammas_evolution",
    "compute_betas_evolution",
    "compute_capacity_gamma_evolution",
    "compute_activation_variance_evolution",
    "select_top_features",
    # SAE utilities
    "create_sae",
    "train_sae_model", 
    "compute_codes",
    "save_sae_checkpoint",
    # Statistics
    "StatisticsComputer",
    "compute_betas",
    # Plotting
    "plot_task_metrics",
]
