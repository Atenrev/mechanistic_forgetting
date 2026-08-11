"""
ViT Strategy for Avalanche-based continual learning experiments.
Provides a training strategy for Vision Transformer models.
"""

from typing import Callable, Optional, List, Union, Sequence
import torch
from torch.optim import Optimizer
from torch.nn import Module, CrossEntropyLoss

from avalanche.benchmarks import CLExperience
from avalanche.training.plugins.evaluation import default_evaluator
from avalanche.training.plugins import SupervisedPlugin, EvaluationPlugin
from avalanche.training.templates import SupervisedTemplate


class ViTStrategy(SupervisedTemplate):
    """
    Strategy for training Vision Transformer models in a continual learning setting.
    
    This strategy extends the base SupervisedTemplate to handle ViT-specific
    functionality like multi-head classifiers and feature extraction.
    """
    
    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        criterion: Callable = CrossEntropyLoss(),
        train_mb_size: int = 128,
        train_epochs: int = 10,
        eval_mb_size: Optional[int] = None,
        device: Union[str, torch.device] = "cuda",
        plugins: Optional[List[SupervisedPlugin]] = None,
        evaluator: Union[
            EvaluationPlugin, Callable[[], EvaluationPlugin]
        ] = default_evaluator,
        eval_every: int = -1,
        use_cosine_scheduler: bool = True,
        task_incremental: bool = True,
        **base_kwargs
    ):
        """
        Initialize the ViT training strategy.
        
        Args:
            model: The ViT model to train
            optimizer: The optimizer to use
            criterion: Loss function (default: CrossEntropyLoss)
            train_mb_size: Training minibatch size
            train_epochs: Number of training epochs per experience
            eval_mb_size: Evaluation minibatch size
            device: Device to use for training
            plugins: List of plugins to use
            evaluator: Evaluation plugin
            eval_every: Evaluation frequency (-1 for only at end)
            use_cosine_scheduler: Whether to use cosine annealing scheduler
            task_incremental: Whether this is task-incremental learning
            **base_kwargs: Additional arguments for SupervisedTemplate
        """
        super().__init__(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            plugins=plugins,
            evaluator=evaluator,
            eval_every=eval_every,
            **base_kwargs
        )
        
        self.use_cosine_scheduler = use_cosine_scheduler
        self.task_incremental = task_incremental
        self.scheduler = None
        
        # Store initial learning rates for resetting before each experience
        self._initial_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def _before_training_exp(self, **kwargs):
        """Called before training on a new experience."""
        super()._before_training_exp(**kwargs)
        
        # Set up cosine annealing scheduler for this experience
        if self.use_cosine_scheduler:
            # Reset learning rate to initial value before creating new scheduler
            # CosineAnnealingLR doesn't reset the LR, it starts from current value
            for param_group, initial_lr in zip(self.optimizer.param_groups, self._initial_lrs):
                param_group['lr'] = initial_lr
            
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, 
                T_max=self.train_epochs
            )
        
        # Switch head for task-incremental learning if model supports it
        if self.task_incremental and hasattr(self.model, 'switch_head'):
            task_id = self.experience.current_experience
            if task_id < len(self.model.heads):
                self.model.switch_head(task_id)

    def _after_training_epoch(self, **kwargs):
        """Called after each training epoch."""
        super()._after_training_epoch(**kwargs)
        
        # Step the scheduler
        if self.scheduler is not None:
            self.scheduler.step()

    def forward(self):
        """Forward pass for the ViT model."""
        output = self.model(self.mb_x)
        # Handle case where model returns tuple (logits, hidden_states)
        if isinstance(output, tuple):
            return output[0]
        return output

    def criterion(self):
        """Compute the loss for the current minibatch."""
        return self._criterion(self.mb_output, self.mb_y)

    def _before_eval_exp(self, **kwargs):
        """Called before evaluation on an experience."""
        super()._before_eval_exp(**kwargs)
        
        # Switch head for evaluation if task-incremental
        if self.task_incremental and hasattr(self.model, 'switch_head'):
            task_id = self.experience.current_experience
            if task_id < len(self.model.heads):
                self.model.switch_head(task_id)


class ViTMultiHeadStrategy(ViTStrategy):
    """
    Strategy for training ViT with multi-head classifier.
    Automatically handles head switching and label remapping.
    """
    
    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        criterion: Callable = CrossEntropyLoss(),
        train_mb_size: int = 128,
        train_epochs: int = 10,
        eval_mb_size: Optional[int] = None,
        device: Union[str, torch.device] = "cuda",
        plugins: Optional[List[SupervisedPlugin]] = None,
        evaluator: Union[
            EvaluationPlugin, Callable[[], EvaluationPlugin]
        ] = default_evaluator,
        eval_every: int = -1,
        labels_per_task: Optional[List[List[int]]] = None,
        **base_kwargs
    ):
        """
        Initialize the multi-head ViT strategy.
        
        Args:
            labels_per_task: List of class labels for each task
            **kwargs: Other arguments passed to ViTStrategy
        """
        super().__init__(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            plugins=plugins,
            evaluator=evaluator,
            eval_every=eval_every,
            task_incremental=True,
            **base_kwargs
        )
        
        self.labels_per_task = labels_per_task or []
        self._current_label_map = {}

    def _before_training_exp(self, **kwargs):
        """Set up label mapping for current task before training."""
        super()._before_training_exp(**kwargs)
        
        task_id = self.experience.current_experience
        if task_id < len(self.labels_per_task):
            labels_in_task = self.labels_per_task[task_id]
            self._current_label_map = {
                old: i for i, old in enumerate(labels_in_task)
            }
        else:
            # Try to infer labels from experience
            self._current_label_map = {}

    def _before_training_iteration(self, **kwargs):
        """Remap labels for training iteration."""
        super()._before_training_iteration(**kwargs)
        
        if self._current_label_map:
            # Remap labels to local task indices
            remapped_y = torch.tensor(
                [self._current_label_map.get(y.item(), y.item()) for y in self.mb_y],
                device=self.device
            )
            self.mbatch[1] = remapped_y

    def _before_eval_exp(self, **kwargs):
        """Set up label mapping for current task before evaluation."""
        super()._before_eval_exp(**kwargs)
        
        task_id = self.experience.current_experience
        if task_id < len(self.labels_per_task):
            labels_in_task = self.labels_per_task[task_id]
            self._current_label_map = {
                old: i for i, old in enumerate(labels_in_task)
            }
        else:
            self._current_label_map = {}

    def _before_eval_iteration(self, **kwargs):
        """Remap labels for evaluation iteration."""
        super()._before_eval_iteration(**kwargs)
        
        if self._current_label_map:
            remapped_y = torch.tensor(
                [self._current_label_map.get(y.item(), y.item()) for y in self.mb_y],
                device=self.device
            )
            self.mbatch[1] = remapped_y
