"""Command-line interface for toy model experiments.

This module provides the argument parser and main entry point
for running experiments from the command line.
"""

import argparse


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for experiment configuration.

    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description="Toy model continual learning experiments"
    )
    
    # Model architecture
    parser.add_argument(
        '--m_dims', type=int, default=20,
        help='Embedding dimension (default: 20)'
    )
    parser.add_argument(
        '--n_tasks', type=int, default=5,
        help='Number of tasks (default: 5)'
    )
    parser.add_argument(
        '--total_features', type=int, default=80,
        help='Total number of features (default: 80)'
    )
    parser.add_argument(
        '--n_heads', type=int, default=5,
        help='Number of heads per task (default: 5)'
    )
    parser.add_argument(
        '--phi_depth', type=int, default=1,
        help='Depth of the encoder Phi (default: 1)'
    )
    parser.add_argument(
        '--phi_nonlinear', default=False, action='store_true',
        help='Enable nonlinearities in encoder Phi'
    )
    parser.add_argument(
        '--study_layer', type=int, default=1,
        help='Layer up to which to study encoder (default: 1)'
    )
    
    # Training configuration
    parser.add_argument(
        '--n_epochs', type=int, default=10000,
        help='Number of training epochs per task (default: 1000)'
    )
    parser.add_argument(
        '--lr', type=float, default=0.001,
        help='Learning rate for Adam optimizer (default: 0.001)'
    )
    parser.add_argument(
        '--n_samples', type=int, default=100000,
        help='Number of samples per task (default: 100000)'
    )
    parser.add_argument(
        '--train_heads', action='store_true', default=True,
        help='Whether to train the heads (default: True)'
    )
    parser.add_argument(
        '--no-train_heads', dest='train_heads', action='store_false',
        help='Keep heads fixed during training'
    )
    
    # Task configuration
    parser.add_argument(
        '--overlap', type=float, default=0.0,
        help='Feature overlap similarity: 0.0 (none/disjoint) to 1.0 (full/shared). '
             'Controls what fraction of all features each task can see. (default: 1.0)'
    )
    parser.add_argument(
        '--importance', type=float, default=0.5,
        help='Importance sharing similarity: 0.0 (different/task-specific) to 1.0 (shared). '
             'Controls how much importance weights are shared across tasks. (default: 0.5)'
    )
    parser.add_argument(
        '--grid_steps', type=int, default=None,
        help='If set, run a grid sweep using linspace(0, 1, grid_steps) on both overlap and '
             'importance axes.'
    )
    parser.add_argument(
        '--overlap_values', type=float, nargs='*', default=None,
        help='Optional explicit overlap values for grid/sweep mode (overrides overlap axis from '
             '--grid_steps if provided).'
    )
    parser.add_argument(
        '--importance_values', type=float, nargs='*', default=None,
        help='Optional explicit importance values for grid/sweep mode (overrides importance axis '
             'from --grid_steps if provided).'
    )
    parser.add_argument(
        '--alpha', type=float, default=None,
        help='Cosine similarity between consecutive heads (default: None)'
    )
    parser.add_argument(
        '--training_mode', choices=['sequential', 'cumulative'], default='sequential',
        help='Training mode: sequential (train on current task only) or '
             'cumulative (train on all tasks seen so far) (default: sequential)'
    )
    parser.add_argument(
        '--run_joint', action='store_true', default=False,
        help='Run joint training on all tasks simultaneously as an upper bound'
    )
    
    # Experiment settings
    parser.add_argument(
        '--seeds', type=int, nargs='*', default=[42],
        help='Random seeds to run (space separated)'
    )
    parser.add_argument(
        '--output_dir', type=str, default='results_debug/toy_model',
        help='Output directory for plots and results'
    )
    parser.add_argument(
        '--log_interval', type=int, default=1000,
        help='Log metrics every N epochs (default: 1000)'
    )
    parser.add_argument(
        '--device', type=str, default=None,
        help='Device to run on (default: cuda if available, else cpu)'
    )
    parser.add_argument(
        '--max_threads', type=int, default=None,
        help='Maximum number of threads for parallel seeds (default: number of seeds)'
    )
    
    return parser.parse_args()


def build_experiment_name(args: argparse.Namespace) -> str:
    """Build experiment name from arguments.

    Args:
        args: Parsed command-line arguments

    Returns:
        Experiment name string
    """
    grid_steps = getattr(args, "grid_steps", None)
    overlap_values = getattr(args, "overlap_values", None)
    importance_values = getattr(args, "importance_values", None)

    if grid_steps is not None or overlap_values is not None or importance_values is not None:
        if overlap_values is not None:
            overlap_descriptor = f"ovals={len(overlap_values)}"
        elif grid_steps is not None:
            overlap_descriptor = f"ovals=linspace{grid_steps}"
        else:
            overlap_descriptor = f"ovals=single"

        if importance_values is not None:
            importance_descriptor = f"ivals={len(importance_values)}"
        elif grid_steps is not None:
            importance_descriptor = f"ivals=linspace{grid_steps}"
        else:
            importance_descriptor = f"ivals=single"
    else:
        overlap_descriptor = f"overlap={args.overlap}"
        importance_descriptor = f"importance={args.importance}"

    return (
        f"mode={args.training_mode}_"
        f"{overlap_descriptor}_"
        f"{importance_descriptor}_"
        f"m_dims={args.m_dims}_"
        f"n_tasks={args.n_tasks}_"
        f"total_features={args.total_features}_"
        f"n_epochs={args.n_epochs}_"
        f"n_samples={args.n_samples}_"
        f"n_heads={args.n_heads}_"
        f"phi_depth={args.phi_depth}_"
        f"phi_nonlinear={args.phi_nonlinear}_"
        f"study_layer={args.study_layer}_"
        f"seeds={'-'.join(str(s) for s in args.seeds)}"
    )
