import argparse
from mechanistic_avalanche.configs import list_experiments


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run ViT experiments with Avalanche for continual learning"
    )
    
    # Experiment arguments
    parser.add_argument("--experiment", type=str, default="CIFAR10_5tasks",
                        choices=list_experiments(),
                        help="Predefined experiment configuration")
    parser.add_argument("--seed_id", type=int, default=0,
                        help="Seed ID (0-4, indexes into SEEDS list)")
    parser.add_argument("--task_sequence", type=int, default=1, choices=[0, 1, 2],
                        help="Task sequence (class ordering)")
    parser.add_argument("--task_incremental", action="store_true",
                        help="Use task-incremental setting (default: class-incremental)")
    
    # Checkpoint/output arguments
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints_avalanche_debug",
                        help="Base directory for checkpoints")
    
    # CL method arguments
    parser.add_argument("--plugins", nargs="*", type=str, default=[""],
                        help="CL plugins: EWC, SI, LwF, ER/Replay, FCR/FeatureCentricReplay")
    parser.add_argument("--ewc_lambda", type=float, default=1.0,
                        help="EWC regularization strength")
    parser.add_argument("--si_lambda", type=float, default=1.0,
                        help="SI regularization strength")
    parser.add_argument("--lwf_alpha", type=float, default=1.0,
                        help="LwF distillation weight")
    parser.add_argument("--replay_size", type=int, default=500,
                        help="Replay buffer size (also used for FCR)")
    
    # Feature-Centric Replay arguments
    parser.add_argument("--fcr_selection_strategy", type=str, default="importance_weighted",
                        choices=["importance_weighted", "top_per_feature", "threshold"],
                        help="FCR sample selection strategy")
    parser.add_argument("--fcr_buffer_mode", type=str, default="fixed",
                        choices=["fixed", "growing"],
                        help="FCR buffer mode: fixed (replace old) or growing")
    parser.add_argument("--fcr_layers", nargs="*", type=int, default=None,
                        help="Layers to train SAEs on (default: [-1] for last layer)")
    parser.add_argument("--fcr_top_k_per_feature", type=int, default=10,
                        help="Samples per feature for 'top_per_feature' strategy")
    parser.add_argument("--fcr_importance_threshold", type=float, default=0.1,
                        help="Importance threshold for 'threshold' strategy")
    parser.add_argument("--fcr_rescore_old_samples", action="store_true",
                        help="Re-score old buffer samples with new SAE")
    
    # Linear Probe metric arguments
    parser.add_argument("--linear_probe", action="store_true",
                        help="Enable linear probe metric evaluation")
    parser.add_argument("--linear_probe_epochs", type=int, default=10,
                        help="Number of epochs to train linear probes")
    parser.add_argument("--linear_probe_lr", type=float, default=0.001,
                        help="Learning rate for linear probe training")
    parser.add_argument("--linear_probe_batch_size", type=int, default=128,
                        help="Batch size for linear probe training")
    
    # Logging arguments
    parser.add_argument("--wandb", action="store_true",
                        help="Log to Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="vit_continual_learning",
                        help="W&B project name")
    
    # Debug
    parser.add_argument("--debug", action="store_true", default=False,
                        help="Debug mode (shorter training)")
    
    return parser.parse_args()