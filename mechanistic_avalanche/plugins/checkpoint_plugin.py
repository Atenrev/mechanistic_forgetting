"""
Checkpoint plugin for Avalanche.
Saves model checkpoints after each experience for later analysis/crosscoder training.
"""

import os
from typing import Optional, Dict, Any

import torch

from avalanche.training.plugins import SupervisedPlugin
from avalanche.training.templates import SupervisedTemplate


class CheckpointPlugin(SupervisedPlugin):
    """
    Plugin for saving model checkpoints after each experience.
    
    This plugin saves:
    - checkpoint_0.pt: Initial model (before any training)
    - checkpoint_1.pt: After task 1
    - ...
    - checkpoint_N.pt: After task N
    
    Directory structure:
        {checkpoints_dir}/seq_{task_sequence}/{experiment_name}/{seed_id}/
            checkpoint_0.pt
            checkpoint_1.pt
            ...
            checkpoint_N.pt
    """
    
    def __init__(
        self,
        checkpoints_dir: str,
        experiment_name: str,
        seed_id: int = 0,
        task_sequence: int = 1,
        verbose: bool = True,
    ):
        """
        Initialize the checkpoint plugin.
        
        Args:
            checkpoints_dir: Base directory for checkpoints (e.g., "checkpoints")
            experiment_name: Name of the experiment (e.g., "CIFAR10_5tasks")
            seed_id: Seed ID for the experiment
            task_sequence: Task sequence number (0, 1, or 2)
            verbose: Whether to print progress
        """
        super().__init__()
        
        self.checkpoints_dir = checkpoints_dir
        self.experiment_name = experiment_name
        self.seed_id = seed_id
        self.task_sequence = task_sequence
        self.verbose = verbose
        
        # Build the checkpoint directory path
        self.save_dir = os.path.join(
            checkpoints_dir, 
            f"seq_{task_sequence}", 
            experiment_name, 
            str(seed_id)
        )
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.num_experiences = 0
    
    def _save_model_checkpoint(
        self,
        model: torch.nn.Module,
        exp_id: int,
        optimizer: Optional[torch.optim.Optimizer] = None,
        val_loss: Optional[float] = None,
        val_acc: Optional[float] = None,
    ) -> None:
        """Save model checkpoint."""
        checkpoint_path = os.path.join(self.save_dir, f"checkpoint_{exp_id}.pt")
        
        checkpoint: Dict[str, Any] = {
            'model_state_dict': model.state_dict(),
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        if val_loss is not None:
            checkpoint['val_loss'] = val_loss
        if val_acc is not None:
            checkpoint['val_acc'] = val_acc
        
        torch.save(checkpoint, checkpoint_path)
        if self.verbose:
            print(f"Checkpoint saved to {checkpoint_path}")
    
    def before_training_exp(
        self,
        strategy: SupervisedTemplate,
        *args,
        **kwargs
    ):
        """Save initial model checkpoint before first experience."""
        exp_id = strategy.experience.current_experience
        
        if exp_id == 0:
            # Save initial checkpoint (before any training)
            self._save_model_checkpoint(strategy.model, exp_id=0)
    
    def after_training_exp(
        self, 
        strategy: SupervisedTemplate, 
        *args, 
        **kwargs
    ):
        """Save model checkpoint after each experience."""
        exp_id = strategy.experience.current_experience
        self.num_experiences = exp_id + 1
        
        # Save checkpoint (exp_id + 1 because 0 is the initial model)
        self._save_model_checkpoint(
            strategy.model, 
            exp_id=exp_id + 1,
            optimizer=strategy.optimizer,
        )


def check_checkpoints_exist(save_dir: str, n_tasks: int) -> bool:
    """
    Check if all required checkpoints exist (checkpoint_0.pt through checkpoint_{n_tasks}.pt).
    
    Args:
        save_dir: Directory where checkpoints are saved
        n_tasks: Number of tasks
        
    Returns:
        True if all n_tasks + 1 checkpoints exist
    """
    for i in range(n_tasks + 1):
        checkpoint_path = os.path.join(save_dir, f"checkpoint_{i}.pt")
        if not os.path.exists(checkpoint_path):
            return False
    return True


def load_checkpoints(save_dir: str, n_tasks: int, verbose: bool = True) -> Dict[int, Dict[str, Any]]:
    """
    Load all checkpoints from disk.
    
    Args:
        save_dir: Directory where checkpoints are saved
        n_tasks: Number of tasks (expects n_tasks + 1 checkpoints: 0 to n_tasks)
        verbose: Whether to print progress
        
    Returns:
        Dictionary mapping exp_id to checkpoint dict
    """
    checkpoints = {}
    
    for exp_id in range(n_tasks + 1):
        checkpoint_path = os.path.join(save_dir, f"checkpoint_{exp_id}.pt")
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        checkpoints[exp_id] = {
            'model_state_dict': {
                k: v.clone() 
                for k, v in checkpoint['model_state_dict'].items()
            },
        }
        if verbose:
            print(f"Loaded checkpoint from {checkpoint_path}")
    
    return checkpoints
