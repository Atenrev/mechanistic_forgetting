"""
Command-line interface utilities for crosscoder analysis.

Provides argument parsing and command execution functions for the main entrypoint.
"""

import argparse
import logging
import os
from typing import List, Any

import torch

from mechanistic_avalanche.plugins.checkpoint_plugin import check_checkpoints_exist, load_checkpoints
from mechanistic_avalanche.configs import (
    get_experiment_config,
    list_experiments,
    get_sae_config,
    SEEDS,
    TASK_SEQUENCES,
)
from mechanistic_avalanche.common.utils import set_seed

from .activations import ActivationExtractor
from .data import create_full_dataloader
from .trainer import CrosscoderTrainer
from .stats_runner import StatisticsRunner
from .analysis import AnalysisRunner


logger = logging.getLogger(__name__)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add common arguments shared by all subcommands."""
    parser.add_argument(
        "--experiment",
        type=str,
        default="CIFAR10_5tasks",
        choices=list_experiments(),
        help="Experiment configuration name",
    )
    parser.add_argument(
        "--seed_id",
        type=int,
        default=0,
        choices=[0, 1, 2, 3, 4],
        help="Seed ID (indexes into SEEDS list)",
    )
    parser.add_argument(
        "--task_sequence",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Task sequence (class ordering)",
    )
    parser.add_argument(
        "--checkpoints_dir",
        type=str,
        default="checkpoints_avalanche",
        help="Base directory for checkpoints",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Directory for dataset files (e.g., CIFAR-10)",
    )


def add_sae_args(parser: argparse.ArgumentParser) -> None:
    """Add SAE-specific arguments."""
    parser.add_argument(
        "--architecture",
        type=str,
        default="TopKSAE",
        choices=["TopKSAE", "BatchTopKSAE", "JumpSAE"],
        help="SAE architecture",
    )
    parser.add_argument(
        "--sparse_factor",
        type=int,
        default=6,
        help="SAE sparsity (top-k value)",
    )
    parser.add_argument(
        "--sae_dim_multiplier",
        type=float,
        default=1.5,
        help="Multiplier for number of SAE concepts",
    )
    parser.add_argument(
        "--layer_hidden_states",
        type=int,
        default=-1,
        help="Which layer to extract activations from (-1 = last)",
    )


def add_analysis_args(parser: argparse.ArgumentParser) -> None:
    """Add analysis-specific arguments."""
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=[0, 1, 2, 3],
        help="List of seed IDs to analyze",
    )
    parser.add_argument(
        "--top_k_features",
        type=int,
        default=5,
        help="Number of top features per task to analyze",
    )
    parser.add_argument(
        "--filter_unique",
        action="store_true",
        default=False,
        help="Keep only features unique to one task",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results_new/crosscoder",
        help="Output directory for analysis results",
    )
    parser.add_argument(
        "--save_csv",
        action="store_true",
        default=True,
        help="Save metrics to CSV file",
    )
    parser.add_argument(
        "--save_plots",
        action="store_true",
        default=True,
        help="Generate and save plots",
    )
    parser.add_argument(
        "--fig_size",
        type=float,
        nargs=2,
        default=[1.3, 1.1],
        help="Figure size for plots (width height)",
    )
    parser.add_argument(
        "--fig_format",
        type=str,
        default="png",
        choices=["png", "pdf", "svg"],
        help="Figure format for plots",
    )
    parser.add_argument(
        "--no_cache",
        action="store_true",
        default=False,
        help="Force recomputation even if cached results exist",
    )


def add_plot_args(parser: argparse.ArgumentParser) -> None:
    """Add plotting-specific arguments."""
    parser.add_argument(
        "--metrics_csv",
        type=str,
        required=True,
        help="Path to the metrics_all.csv file to plot from",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save plots (defaults to the same directory as the CSV)",
    )
    parser.add_argument(
        "--fig_size",
        type=float,
        nargs=2,
        default=[1.3, 1.1],
        help="Figure size for plots (width height)",
    )
    parser.add_argument(
        "--fig_format",
        type=str,
        default="png",
        choices=["png", "pdf", "svg"],
        help="Figure format for plots",
    )


class _ExperimentContext:
    """Holds shared context for training and statistics commands."""
    
    def __init__(self, args: argparse.Namespace):
        self.args = args
    
    def setup(self) -> bool:
        """Load experiment config and checkpoints. Returns True on success."""
        try:
            self.config = get_experiment_config(self.args.experiment)
        except ValueError:
            logger.error(f"Unknown experiment: {self.args.experiment}. Available: {list_experiments()}")
            return False

        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Set seed
        seed = SEEDS[self.args.seed_id]
        set_seed(seed)

        # Build checkpoint directory path
        self.save_dir = os.path.join(
            self.args.checkpoints_dir,
            f"seq_{self.args.task_sequence}",
            self.args.experiment,
            str(self.args.seed_id)
        )

        # Get task configuration
        self.labels_per_task = TASK_SEQUENCES[self.args.task_sequence]
        self.n_tasks = len(self.labels_per_task)
        self.classes_per_task = len(self.labels_per_task[0])

        # Verify checkpoints exist
        if not check_checkpoints_exist(self.save_dir, self.n_tasks):
            logger.error(f"Not all checkpoints found in {self.save_dir}.")
            logger.error("Run main_avalanche.py first to generate checkpoints.")
            return False

        logger.info(f"Loading {self.n_tasks + 1} checkpoints from {self.save_dir}...")
        self.checkpoints = load_checkpoints(self.save_dir, self.n_tasks, verbose=True)

        # Create SAE config
        model_config = self.config.model_config
        self.sae_config = get_sae_config(
            hidden_size=model_config.hidden_size,
            architecture=self.args.architecture,
            sparse_factor=self.args.sparse_factor,
            sae_dim_multiplier=self.args.sae_dim_multiplier,
            layer_hidden_states=self.args.layer_hidden_states,
        )

        return True


def run_training(args: argparse.Namespace) -> bool:
    """
    Run crosscoder/SAE training.
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        True if training was successful, False otherwise
    """
    logger.info("=" * 60)
    logger.info("Starting crosscoder training...")
    logger.info("=" * 60)
    
    ctx = _ExperimentContext(args)
    if not ctx.setup():
        return False

    model_config = ctx.config.model_config
    training_config = ctx.config.training_config

    # Create train dataloader
    logger.info("Creating train dataloader...")
    train_loader = create_full_dataloader(
        dataset=ctx.config.dataset,
        image_size=model_config.image_size,
        batch_size=training_config.batch_size,
        train=True,
        data_dir=args.data_dir,
    )
    
    # Create extractor 
    if ctx.config.task_incremental:
        num_classes_per_head = [ctx.classes_per_task] * ctx.n_tasks
    else:
        num_classes_per_head = [ctx.classes_per_task*ctx.n_tasks] * ctx.n_tasks
    
    activation_extractor = ActivationExtractor(ctx.device)

    # Create trainer
    trainer = CrosscoderTrainer(
        save_dir=ctx.save_dir,
        model_checkpoints=ctx.checkpoints,
        activation_extractor=activation_extractor,
        # model_config=model_config,
        # num_classes_per_head=[ctx.classes_per_task] * ctx.n_tasks,
        sae_config=ctx.sae_config,
        train_loader=train_loader,
        image_size=model_config.image_size,
        patch_size=model_config.patch_size,
        device=str(ctx.device),
    )

    return trainer.train()


def run_statistics(args: argparse.Namespace) -> bool:
    """
    Run statistics computation from existing SAE checkpoint.
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        True if statistics computation was successful, False otherwise
    """
    logger.info("=" * 60)
    logger.info("Starting statistics computation...")
    logger.info("=" * 60)
    
    ctx = _ExperimentContext(args)
    if not ctx.setup():
        return False

    model_config = ctx.config.model_config
    training_config = ctx.config.training_config

    # Create test dataloader
    logger.info("Creating test dataloader...")
    test_loader = create_full_dataloader(
        dataset=ctx.config.dataset,
        image_size=model_config.image_size,
        batch_size=training_config.batch_size,
        train=False,
        data_dir=args.data_dir,
    )
    
    # Create extractor 
    activation_extractor = ActivationExtractor(ctx.device)

    # Create statistics runner
    runner = StatisticsRunner(
        save_dir=ctx.save_dir,
        model_checkpoints=ctx.checkpoints,
        activation_extractor=activation_extractor,
        labels_per_task=ctx.labels_per_task,
        sae_config=ctx.sae_config,
        test_loader=test_loader,
        image_size=model_config.image_size,
        patch_size=model_config.patch_size,
        device=str(ctx.device),
    )

    return runner.run()


def run_analysis(args: argparse.Namespace) -> bool:
    """
    Run metrics evolution analysis across seeds.
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        True if analysis was successful, False otherwise
    """
    logger.info("=" * 60)
    logger.info("Starting metrics evolution analysis...")
    logger.info("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create analysis runner
    runner = AnalysisRunner(
        experiment_name=args.experiment,
        checkpoints_dir=args.checkpoints_dir,
        task_sequence=args.task_sequence,
        seeds=args.seeds,
        architecture=args.architecture,
        sparse_factor=args.sparse_factor,
        layer_hidden_states=args.layer_hidden_states,
        top_k_features=args.top_k_features,
        filter_unique=args.filter_unique,
        output_dir=args.output_dir,
        device=str(device),
    )
    
    # Run analysis
    mean, std, output_path = runner.run(
        save_csv=args.save_csv,
        save_plots=args.save_plots,
        fig_size=tuple(args.fig_size),
        fig_format=args.fig_format,
        use_cache=not args.no_cache,
    )
    
    if mean:
        logger.info(f"Analysis complete. Results saved to: {output_path}")
        return True
    else:
        logger.error("Analysis failed - no results generated.")
        return False


def run_plotting(args: argparse.Namespace) -> bool:
    """
    Regenerate plots from an existing metrics CSV.
    
    Args:
        args: Parsed command-line arguments
        
    Returns:
        True if plotting was successful, False otherwise
    """
    logger.info("=" * 60)
    logger.info(f"Regenerating plots from {args.metrics_csv}...")
    logger.info("=" * 60)
    
    if not os.path.exists(args.metrics_csv):
        logger.error(f"Metrics CSV not found: {args.metrics_csv}")
        return False
    
    output_dir = args.output_dir or os.path.dirname(args.metrics_csv)
    if not output_dir:
        output_dir = "."
        
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        from .analysis import _load_cached_results, generate_plots
        mean, std = _load_cached_results(args.metrics_csv)
        generate_plots(
            mean, 
            std, 
            output_dir, 
            tuple(args.fig_size), 
            args.fig_format
        )
        logger.info(f"Plots regenerated in: {output_dir}")
        return True
    except Exception as e:
        logger.error(f"Failed to regenerate plots: {e}")
        return False
