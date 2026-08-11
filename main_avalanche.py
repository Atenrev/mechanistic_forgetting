"""
Main script for running ViT experiments with Avalanche.
Ports the real_models experiments to use Avalanche's continual learning framework.

This script follows the same directory structure and checkpointing conventions
as real_models to ensure compatibility with the analysis tools.

Example usage:
    # Train the model (saves checkpoints)
    python main_avalanche.py --experiment CIFAR10_5tasks --seed_id 0 --task_sequence 1

If checkpoints already exist, training is skipped automatically.
"""

import os
import json
import logging
import argparse
from typing import List, Optional, Dict
from dataclasses import asdict, replace

import torch
from torch.utils.data import DataLoader

from avalanche.benchmarks import SplitMNIST, SplitFMNIST, SplitCIFAR10, SplitCIFAR100
from avalanche.training.supervised import Naive
from avalanche.training.plugins import (
    EvaluationPlugin,
    ReplayPlugin,
    EWCPlugin,
    SynapticIntelligencePlugin,
    LwFPlugin,
)
from avalanche.evaluation.metrics import (
    loss_metrics,
    accuracy_metrics,
    forgetting_metrics,
)
from avalanche.logging import InteractiveLogger

from mechanistic_avalanche.parse_args import parse_args
from mechanistic_avalanche.models import ViTClassifier, ViTClassifierSingleHead
from mechanistic_avalanche.strategies import ViTStrategy, ViTMultiHeadStrategy
from mechanistic_avalanche.transforms import (
    ViTCIFAR10Transform,
    ViTCIFAR100Transform,
    ViTMNISTTransform,
    ViTFashionMNISTTransform,
)
from mechanistic_avalanche.plugins import CheckpointPlugin, check_checkpoints_exist, FeatureCentricReplayPlugin
from mechanistic_avalanche.loggers import CSVLogger, WandBLogger
from mechanistic_avalanche.common.utils import set_seed
from mechanistic_avalanche.metrics import LinearProbeMetric
from mechanistic_avalanche.configs import (
    get_experiment_config,
    list_experiments,
    SEEDS,
    TASK_SEQUENCES,
    ViTModelConfig,
    TrainingConfig,
    CIFAR10_MODEL_CONFIG,
    MNIST_MODEL_CONFIG,
    FASHION_MNIST_MODEL_CONFIG,
    CIFAR10_TRAIN_CONFIG,
    MNIST_TRAIN_CONFIG,
    FASHION_MNIST_TRAIN_CONFIG,
)

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ======================== Dataset Configs ========================

DATASET_CONFIGS = {
    "CIFAR10": {
        "model_config": CIFAR10_MODEL_CONFIG,
        "training": CIFAR10_TRAIN_CONFIG,
    },
    "MNIST": {
        "model_config": MNIST_MODEL_CONFIG,
        "training": MNIST_TRAIN_CONFIG,
    },
    "FASHION_MNIST": {
        "model_config": FASHION_MNIST_MODEL_CONFIG,
        "training": FASHION_MNIST_TRAIN_CONFIG,
    },
}


# ======================== Benchmark & DataLoader Creation ========================

def create_benchmark(
    dataset: str,
    n_tasks: int,
    task_sequence: int,
    image_size: int,
    seed: int,
    task_incremental: bool = True,
):
    """Create an Avalanche benchmark based on the configuration."""
    dataset_upper = dataset.upper()
    
    # Get class ordering
    if task_sequence in TASK_SEQUENCES:
        class_order = []
        for task_classes in TASK_SEQUENCES[task_sequence]:
            class_order.extend(task_classes)
    else:
        class_order = list(range(10))
    
    if dataset_upper == "CIFAR10":
        train_transform, test_transform = ViTCIFAR10Transform(image_size=image_size)
        benchmark = SplitCIFAR10(
            n_experiences=n_tasks,
            fixed_class_order=class_order[:10],
            seed=seed,
            train_transform=train_transform,
            eval_transform=test_transform,
            return_task_id=task_incremental,
        )
    elif dataset_upper == "MNIST":
        train_transform, test_transform = ViTMNISTTransform(image_size=image_size)
        benchmark = SplitMNIST(
            n_experiences=n_tasks,
            fixed_class_order=class_order[:10],
            seed=seed,
            train_transform=train_transform,
            eval_transform=test_transform,
            return_task_id=task_incremental,
        )
    elif dataset_upper in ["FASHION_MNIST", "FMNIST"]:
        train_transform, test_transform = ViTFashionMNISTTransform(image_size=image_size)
        benchmark = SplitFMNIST(
            n_experiences=n_tasks,
            fixed_class_order=class_order[:10],
            seed=seed,
            train_transform=train_transform,
            eval_transform=test_transform,
            return_task_id=task_incremental,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    return benchmark, train_transform, test_transform


# ======================== Model Creation ========================

def create_model(
    model_config: ViTModelConfig,
    n_tasks: int,
    classes_per_task: int,
    task_incremental: bool,
    device: torch.device,
):
    """Create a ViT model based on the configuration."""
    vit_config = model_config.to_vit_config()
    
    if task_incremental:
        num_classes_per_head = [classes_per_task] * n_tasks
        model = ViTClassifier(
            config=vit_config,
            num_classes=num_classes_per_head,
        )
    else:
        total_classes = n_tasks * classes_per_task
        model = ViTClassifierSingleHead(
            config=vit_config,
            num_classes=total_classes,
        )
    
    return model.to(device)


# ======================== Strategy Creation ========================

def create_strategy(
    model: torch.nn.Module,
    training_config: TrainingConfig,
    task_incremental: bool,
    task_sequence: int,
    plugins_config: List[Dict],
    checkpoint_plugin: Optional[CheckpointPlugin],
    device: torch.device,
    logs_dir: str,
    use_wandb: bool = False,
    wandb_project: str = "vit_continual_learning",
    wandb_run_name: str = "experiment",
    config_dict: Optional[Dict] = None,
    use_linear_probe: bool = False,
    linear_probe_config: Optional[Dict] = None,
):
    """Create the training strategy with all plugins and loggers.
    
    Args:
        plugins_config: List of plugin configurations. Each dict should have:
            - "name": Plugin name (e.g., "EWC", "SI", "LwF", "ER", "FCR")
            - Additional keys for plugin-specific parameters
            
            Examples:
                {"name": "EWC", "ewc_lambda": 1.0}
                {"name": "SI", "si_lambda": 1.0}
                {"name": "LwF", "alpha": 1.0, "temperature": 2}
                {"name": "ER", "mem_size": 500}
                {"name": "FCR", "mem_size": 500, "selection_strategy": "importance_weighted", ...}
        use_linear_probe: Whether to include linear probe metric
        linear_probe_config: Configuration dict for linear probe metric
    """
    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config.lr_ft,
        weight_decay=training_config.weight_decay,
    )
    
    # Criterion
    criterion = torch.nn.CrossEntropyLoss()
    
    # Loggers
    loggers = [InteractiveLogger()]
    os.makedirs(logs_dir, exist_ok=True)
    loggers.append(CSVLogger(logs_dir))
    
    if use_wandb:
        loggers.append(WandBLogger(
            project_name=wandb_project,
            run_name=wandb_run_name,
            config=config_dict,
        ))
    
    # Metrics
    metrics = [
        loss_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        accuracy_metrics(minibatch=True, epoch=True, experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
    ]
    
    # Add linear probe metric if requested
    if use_linear_probe:
        linear_probe_config = linear_probe_config or {}
        linear_probe_metric = LinearProbeMetric(
            probe_epochs=linear_probe_config.get('probe_epochs', 10),
            probe_lr=linear_probe_config.get('probe_lr', 0.001),
            probe_batch_size=linear_probe_config.get('probe_batch_size', 128),
            verbose=linear_probe_config.get('verbose', True),
        )
        metrics.append(linear_probe_metric)
    
    eval_plugin = EvaluationPlugin(*metrics, loggers=loggers)
    
    # Plugins
    plugins = []
    
    # Add CL method plugins from config
    for plugin_cfg in plugins_config:
        name = plugin_cfg.get("name", "")
        if name == "EWC":
            plugins.append(EWCPlugin(ewc_lambda=plugin_cfg.get("ewc_lambda", 1.0)))
        elif name == "SI":
            plugins.append(SynapticIntelligencePlugin(si_lambda=plugin_cfg.get("si_lambda", 1.0)))
        elif name == "LwF":
            plugins.append(LwFPlugin(
                alpha=plugin_cfg.get("alpha", 1.0),
                temperature=plugin_cfg.get("temperature", 2),
            ))
        elif name in ("ER", "Replay"):
            plugins.append(ReplayPlugin(mem_size=plugin_cfg.get("mem_size", 500)))
        elif name in ("FCR", "FeatureCentricReplay"):
            plugins.append(FeatureCentricReplayPlugin(
                mem_size=plugin_cfg.get("mem_size", 500),
                buffer_mode=plugin_cfg.get("buffer_mode", "fixed"),
                layers=plugin_cfg.get("layers"),
                selection_strategy=plugin_cfg.get("selection_strategy", "importance_weighted"),
                top_k_per_feature=plugin_cfg.get("top_k_per_feature", 10),
                importance_threshold=plugin_cfg.get("importance_threshold", 0.1),
                rescore_old_samples=plugin_cfg.get("rescore_old_samples", False),
                verbose=plugin_cfg.get("verbose", True),
            ))
    
    # Add checkpoint plugin
    if checkpoint_plugin is not None:
        plugins.append(checkpoint_plugin)
    
    # Get labels per task for multi-head strategy
    labels_per_task = TASK_SEQUENCES.get(task_sequence)
    
    # Create strategy
    if task_incremental:
        strategy = ViTMultiHeadStrategy(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_mb_size=training_config.batch_size,
            train_epochs=training_config.epochs,
            eval_mb_size=training_config.batch_size,
            device=device,
            plugins=plugins,
            evaluator=eval_plugin,
            use_cosine_scheduler=training_config.use_cosine_scheduler,
            labels_per_task=labels_per_task,
        )
    else:
        strategy = ViTStrategy(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_mb_size=training_config.batch_size,
            train_epochs=training_config.epochs,
            eval_mb_size=training_config.batch_size,
            device=device,
            plugins=plugins,
            evaluator=eval_plugin,
            use_cosine_scheduler=training_config.use_cosine_scheduler,
            task_incremental=False,
        )
    
    return strategy


# ======================== Main Experiment Runner ========================

def run_experiment(
    experiment_name: str,
    seed_id: int = 0,
    task_sequence: int = 1,
    task_incremental: bool = False,
    checkpoints_dir: str = "checkpoints",
    plugins: Optional[List[Dict]] = None,
    use_wandb: bool = False,
    wandb_project: str = "vit_continual_learning",
    debug: bool = False,
    use_linear_probe: bool = False,
    linear_probe_config: Optional[Dict] = None,
):
    """
    Run a single experiment.
    
    This follows the same structure as real_models/run_experiment.py.
    Checkpoints are saved to: {checkpoints_dir}/seq_{task_sequence}/{experiment_name}/{seed_id}/
    
    Args:
        plugins: List of plugin configurations. Each dict should have:
            - "name": Plugin name (e.g., "EWC", "SI", "LwF", "ER", "FCR")
            - Additional keys for plugin-specific parameters
            
            Examples:
                [{"name": "EWC", "ewc_lambda": 1.0}]
                [{"name": "ER", "mem_size": 500}]
                [{"name": "FCR", "mem_size": 500, "selection_strategy": "importance_weighted"}]
        use_linear_probe: Whether to use linear probe metric
        linear_probe_config: Configuration for linear probe metric
    """
    plugins = plugins or []
    
    # Get experiment configuration
    try:
        config = get_experiment_config(experiment_name)
    except ValueError:
        logger.error(f"Unknown experiment: {experiment_name}. Available: {list_experiments()}")
        return
    
    # Get seed
    seed = SEEDS[seed_id]
    set_seed(seed)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Build checkpoint directory (matching real_models structure)
    save_dir = os.path.join(
        checkpoints_dir,
        f"seq_{task_sequence}",
        experiment_name,
        str(seed_id)
    )
    os.makedirs(save_dir, exist_ok=True)
    logs_dir = os.path.join(save_dir, "logs")
    
    logger.info(f"Checkpoint directory: {save_dir}")
    
    # Override with command-line task_sequence
    labels_per_task = TASK_SEQUENCES[task_sequence]
    n_tasks = len(labels_per_task)
    classes_per_task = len(labels_per_task[0])
    
    # Check if all checkpoints already exist (skip training if so)
    checkpoints_exist = check_checkpoints_exist(save_dir, n_tasks)
    if checkpoints_exist:
        logger.info(f"Found {n_tasks + 1} existing checkpoints. Skipping training...")
    
    # Model config
    model_config = config.model_config
    training_config = config.training_config
    
    # Override epochs for debug mode
    if debug:
        training_config = replace(training_config, epochs=1)
    
    # Create benchmark
    logger.info(f"Creating benchmark for {config.dataset}...")
    benchmark, _, _ = create_benchmark(
        dataset=config.dataset,
        n_tasks=n_tasks,
        task_sequence=task_sequence,
        image_size=model_config.image_size,
        seed=seed,
        task_incremental=task_incremental,
    )
    
    # Create model
    logger.info("Creating ViT model...")
    model = create_model(
        model_config=model_config,
        n_tasks=n_tasks,
        classes_per_task=classes_per_task,
        task_incremental=task_incremental,
        device=device,
    )
    
    # Create checkpoint plugin
    checkpoint_plugin = CheckpointPlugin(
        checkpoints_dir=checkpoints_dir,
        experiment_name=experiment_name,
        seed_id=seed_id,
        task_sequence=task_sequence,
        verbose=True,
    )
    
    # Save experiment config
    config_dict = {
        "experiment_name": experiment_name,
        "seed_id": seed_id,
        "seed": seed,
        "task_sequence": task_sequence,
        "dataset": config.dataset,
        "n_tasks": n_tasks,
        "classes_per_task": classes_per_task,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "plugins": plugins,
        "task_incremental": task_incremental,
    }
    
    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=4)
    
    # Check if all checkpoints already exist (skip training if so)
    if checkpoints_exist:
        logger.info(f"All {n_tasks + 1} checkpoints already exist. Skipping training.")
        logger.info(f"To train crosscoder, run: python train_crosscoder.py --experiment {experiment_name} --seed_id {seed_id} --task_sequence {task_sequence}")
        return None
    
    # Create strategy
    logger.info("Creating training strategy...")
    strategy = create_strategy(
        model=model,
        training_config=training_config,
        task_incremental=task_incremental,
        task_sequence=task_sequence,
        plugins_config=plugins,
        checkpoint_plugin=checkpoint_plugin,
        device=device,
        logs_dir=logs_dir,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_run_name=f"{experiment_name}_seq{task_sequence}_seed{seed_id}",
        config_dict=config_dict,
        use_linear_probe=use_linear_probe,
        linear_probe_config=linear_probe_config,
    )
    
    # Training loop
    logger.info("Starting training...")
    
    for exp_id, train_exp in enumerate(benchmark.train_stream):
        logger.info(f"Training on experience {exp_id + 1}/{n_tasks}...")
        
        strategy.train(train_exp)
        
        logger.info(f"Evaluating after experience {exp_id + 1}...")
        strategy.eval(benchmark.test_stream)
    
    # Checkpoints are saved by CheckpointPlugin
    logger.info(f"Training completed! Checkpoints saved to {save_dir}")
    
    return strategy


def _build_plugin_configs(args):
    """Convert plugin names and individual args into list of config dicts."""
    plugin_configs = []
    
    for plugin_name in (args.plugins or []):
        name_upper = plugin_name.upper()
        
        if name_upper == "EWC":
            plugin_configs.append({
                "name": "EWC",
                "ewc_lambda": args.ewc_lambda,
            })
        elif name_upper == "SI":
            plugin_configs.append({
                "name": "SI",
                "si_lambda": args.si_lambda,
            })
        elif name_upper == "LWF":
            plugin_configs.append({
                "name": "LwF",
                "alpha": args.lwf_alpha,
                "temperature": 2,
            })
        elif name_upper in ("ER", "REPLAY"):
            plugin_configs.append({
                "name": "ER",
                "mem_size": args.replay_size,
            })
        elif name_upper in ("FCR", "FEATURECENTRICREPLAY"):
            plugin_configs.append({
                "name": "FCR",
                "mem_size": args.replay_size,
                "buffer_mode": args.fcr_buffer_mode,
                "layers": args.fcr_layers,
                "selection_strategy": args.fcr_selection_strategy,
                "top_k_per_feature": args.fcr_top_k_per_feature,
                "importance_threshold": args.fcr_importance_threshold,
                "rescore_old_samples": args.fcr_rescore_old_samples,
                "verbose": True,
            })
    
    return plugin_configs


def main():
    """Main entry point."""
    args = parse_args()
    
    # Build plugin configs from args
    plugins = _build_plugin_configs(args)
    
    # Build linear probe config from args
    linear_probe_config = None
    if args.linear_probe:
        linear_probe_config = {
            'probe_epochs': args.linear_probe_epochs,
            'probe_lr': args.linear_probe_lr,
            'probe_batch_size': args.linear_probe_batch_size,
            'verbose': True,
        }
        
    run_experiment(
        experiment_name=args.experiment,
        seed_id=args.seed_id,
        task_sequence=args.task_sequence,
        task_incremental=args.task_incremental,
        checkpoints_dir=args.checkpoints_dir,
        plugins=plugins,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        debug=args.debug,
        use_linear_probe=args.linear_probe,
        linear_probe_config=linear_probe_config,
    )


if __name__ == "__main__":
    main()