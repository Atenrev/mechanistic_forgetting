# toy_experiments - Modular continual learning experiments
"""
Toy model experiments for mechanistic continual learning analysis.

Modules:
- model: Neural network architecture with encoder and task-specific heads
- data: Data generation utilities for continual learning tasks
- training: Training and evaluation functions
- metrics: Capacity, gamma, and other metric computations
- theory: Theoretical bound computations
- visualization: Plotting and result output
- experiment: Experiment orchestration and configuration
- cli: Command-line interface utilities
- logging: Metrics logging utilities
"""

from .model import FeatureReaderModel
from .data import generate_task_data
from .training import train_model, evaluate_model, evaluate_all_tasks
from .experiment import run_experiments, simulate_continual_learning
from .logging import MetricsLogger, MetricComputer

__all__ = [
    "FeatureReaderModel",
    "generate_task_data",
    "train_model",
    "evaluate_model",
    "evaluate_all_tasks",
    "run_experiments",
    "simulate_continual_learning",
    "MetricsLogger",
    "MetricComputer",
]
