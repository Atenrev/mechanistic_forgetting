#!/usr/bin/env python
"""
Main entrypoint for crosscoder/SAE analysis.

This script provides subcommands for:
- train: Train a crosscoder/SAE on model checkpoints
- stats: Compute statistics from an existing SAE checkpoint
- analyze: Run metrics evolution analysis across seeds
- plot: Regenerate plots from an existing metrics CSV
- all: Run training, statistics, and analysis

Usage:
    python main_crosscoder_analysis.py train --experiment CIFAR10_5tasks --seed_id 0
    python main_crosscoder_analysis.py stats --experiment CIFAR10_5tasks --seed_id 0
    python main_crosscoder_analysis.py analyze --experiment CIFAR10_5tasks --seeds 0 1 2 3
    python main_crosscoder_analysis.py plot --metrics_csv results/crosscoder/exp=.../metrics_all.csv
    python main_crosscoder_analysis.py all --experiment CIFAR10_5tasks --seed_id 0

Prerequisites:
    - Model checkpoints must exist in: {checkpoints_dir}/seq_{task_sequence}/{experiment_name}/{seed_id}/
    - Run main_avalanche.py first to generate the checkpoints
"""

import argparse
import logging
import sys

from crosscoder_utilities.cli import (
    add_common_args,
    add_sae_args,
    add_analysis_args,
    add_plot_args,
    run_training,
    run_statistics,
    run_analysis,
    run_plotting,
)


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        description="Crosscoder/SAE analysis for mechanistic continual learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train subcommand
    train_parser = subparsers.add_parser(
        "train",
        help="Train a crosscoder/SAE on model checkpoints",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_args(train_parser)
    add_sae_args(train_parser)
    
    # Stats subcommand
    stats_parser = subparsers.add_parser(
        "stats",
        help="Compute statistics from an existing SAE checkpoint",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_args(stats_parser)
    add_sae_args(stats_parser)
    
    # Analyze subcommand
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run metrics evolution analysis across seeds",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_args(analyze_parser)
    add_sae_args(analyze_parser)
    add_analysis_args(analyze_parser)
    
    # Plot subcommand
    plot_parser = subparsers.add_parser(
        "plot",
        help="Regenerate plots from an existing metrics CSV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_plot_args(plot_parser)
    
    # All subcommand (train + stats for single seed, then analyze across seeds)
    all_parser = subparsers.add_parser(
        "all",
        help="Run training, statistics, and analysis",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_args(all_parser)
    add_sae_args(all_parser)
    
    return parser


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    # Configure logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    
    if args.command == "train":
        success = run_training(args)
    elif args.command == "stats":
        success = run_statistics(args)
    elif args.command == "analyze":
        success = run_analysis(args)
    elif args.command == "plot":
        success = run_plotting(args)
    elif args.command == "all":
        # Run train + stats for the specified seed
        success = run_training(args)
        if success:
            success = run_statistics(args)
    else:
        parser.print_help()
        sys.exit(1)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
