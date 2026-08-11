"""Training and evaluation utilities for continual learning.

This module provides functions for training models on tasks and
evaluating their performance, with integrated metrics logging.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Any, Callable, Dict, List, Optional, Union, cast

from toy_experiments.model import FeatureReaderModel
from toy_experiments.logging import MetricsLogger


def compute_loss_torch(
    model: FeatureReaderModel,
    features: torch.Tensor,
    targets: torch.Tensor,
    task_id: int
) -> torch.Tensor:
    """Compute MSE loss for a specific task.

    Args:
        model: The continual learning model
        features: Input features tensor
        targets: Target values tensor
        task_id: Index of the task

    Returns:
        MSE loss as a tensor
    """
    predictions, _ = model(features, task_id)
    return nn.MSELoss()(predictions, targets)


def compute_multitask_loss(
    model: FeatureReaderModel,
    features: torch.Tensor,
    targets: torch.Tensor,
    task_ids: torch.Tensor
) -> torch.Tensor:
    """Compute MSE loss for multi-task data where each sample has its own task.
    
    Optimized to perform a single encoder pass for the entire batch.
    
    Args:
        model: The continual learning model
        features: Input features tensor of shape (n_samples, n_features)
        targets: Target values tensor of shape (n_samples,) or (n_samples, n_heads)
        task_ids: Task ID for each sample of shape (n_samples,)
        
    Returns:
        Combined MSE loss as a tensor
    """
    # Single encoder pass for the entire batch
    activations = model.encoder(features)
    
    # Get unique tasks in this batch
    unique_tasks = torch.unique(task_ids)
    
    total_loss = torch.tensor(0.0, device=features.device)
    total_samples = features.shape[0]
    
    for task_id in unique_tasks:
        task_id_int = int(task_id.item())
        # Get activations and targets for this task
        mask = (task_ids == task_id)
        task_activations = activations[mask]
        task_targets = targets[mask]
        
        # Forward pass through this task's head only
        predictions = model.heads[task_id_int](task_activations)
        
        # Handle dimension mismatch for single-head case
        if predictions.dim() != task_targets.dim():
            if predictions.dim() == 1:
                predictions = predictions.unsqueeze(-1)
            else:
                task_targets = task_targets.unsqueeze(-1)
        
        # Sum of squared errors for this task
        task_loss = torch.sum((predictions - task_targets)**2)
        total_loss = total_loss + task_loss
    
    # Return mean loss across all samples
    return total_loss / total_samples if total_samples > 0 else total_loss


def train_model(
    model: FeatureReaderModel,
    features: np.ndarray,
    targets: np.ndarray,
    task_ids: Union[int, np.ndarray],
    n_epochs: int = 1000,
    lr: float = 0.001,
    train_encoder: bool = True,
    train_heads: bool = True,
    logger: Optional[MetricsLogger] = None,
    metric_callbacks: Optional[Dict[str, Callable[[], float]]] = None,
    log_interval: int = 1
) -> List[float]:
    """Unified training function for single-task and multi-task training.

    Trains the encoder and/or task head(s) using Adam optimizer with MSE loss.
    Optionally logs metrics at each epoch.
    
    This function handles both:
    - Single-task training: when task_ids is an integer
    - Multi-task training: when task_ids is an array with per-sample task IDs

    Args:
        model: The continual learning model
        features: Training features of shape (n_samples, n_features)
        targets: Training targets of shape (n_samples,) or (n_samples, n_heads)
        task_ids: Either a single task index (int) or array of per-sample task IDs
        n_epochs: Number of training epochs
        lr: Learning rate for Adam optimizer
        train_encoder: Whether to train the encoder parameters
        train_heads: Whether to train the task head parameters
        logger: Optional MetricsLogger for logging metrics
        metric_callbacks: Optional dict of metric_name -> callback function
        log_interval: How often to log metrics (every N epochs)

    Returns:
        List of loss values for each epoch
    """
    device = next(model.parameters()).device
    features_torch = torch.FloatTensor(features).to(device)
    targets_torch = torch.FloatTensor(targets).to(device)
    
    # Normalize task_ids to array format for unified handling
    if isinstance(task_ids, (int, np.integer)):
        # Single task: create uniform task IDs array
        task_ids_array = np.full(features.shape[0], task_ids, dtype=np.int64)
        current_task = int(task_ids)
    else:
        task_ids_array = np.asarray(task_ids, dtype=np.int64)
        current_task = int(np.max(task_ids_array))
    
    task_ids_torch = torch.LongTensor(task_ids_array).to(device)
    unique_tasks = np.unique(task_ids_array)

    # Collect parameters to optimize
    params: List[Any] = []
    if train_encoder:
        params.extend(model.encoder.parameters())
    if train_heads:
        for t in unique_tasks:
            heads_module = cast(nn.Module, model.heads[int(t)])
            params.extend(heads_module.parameters())

    if not params:
        return []

    optimizer = optim.Adam(params, lr=lr)
    losses: List[float] = []
    model.train()
    
    training_exp = current_task + 1  # 1-indexed

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        
        # Use multi-task loss (works for single task too)
        loss = compute_multitask_loss(model, features_torch, targets_torch, task_ids_torch)
        loss.backward()
        
        # Log gradient norm
        grad_norm = 0.0
        for p in params:
            if p.grad is not None:
                grad_norm += p.grad.data.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5
        
        # Implement gradient clipping
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        
        optimizer.step()
        losses.append(loss.item())
        
        # Log metrics if logger is provided
        if logger is not None and epoch % log_interval == 0:
            # Log training loss
            logger.log('train_loss', loss.item(), training_exp, epoch)
            logger.log('grad_norm', grad_norm, training_exp, epoch)
            
            # Log custom metrics via callbacks
            if metric_callbacks:
                for metric_name, callback in metric_callbacks.items():
                    value = callback()
                    logger.log(metric_name, value, training_exp, epoch)
            
            logger.step()

    return losses


def evaluate_model(
    model: FeatureReaderModel,
    features: np.ndarray,
    targets: np.ndarray,
    task_id: int
) -> float:
    """Evaluate model on given data.

    Args:
        model: The continual learning model
        features: Test features of shape (n_samples, n_features)
        targets: Test targets of shape (n_samples,) or (n_samples, n_heads)
        task_id: Index of the task to evaluate

    Returns:
        MSE loss as float
    """
    model.eval()
    device = next(model.parameters()).device
    features_arr = np.asarray(features)
    targets_arr = np.asarray(targets)

    with torch.no_grad():
        features_torch = torch.FloatTensor(features_arr).to(device)
        targets_torch = torch.FloatTensor(targets_arr).to(device)
        predictions, _ = model(features_torch, task_id)
        
        if len(predictions.shape) != len(targets_torch.shape):
            predictions = predictions.unsqueeze(-1)
        
        loss = nn.MSELoss()(predictions, targets_torch).item()

    return float(loss)


def evaluate_all_tasks(
    model: FeatureReaderModel,
    tasks_data: List,
    logger: Optional[MetricsLogger] = None,
    training_exp: int = 1,
    epoch: int = 0
) -> Dict[int, float]:
    """Evaluate model on all tasks and optionally log results.
    
    Args:
        model: The continual learning model
        tasks_data: List of (F_train, F_test, y_train, y_test, task_beta, task_features)
        logger: Optional MetricsLogger for logging
        training_exp: Current training experience (1-indexed)
        epoch: Current epoch
        
    Returns:
        Dictionary mapping task_idx to accuracy (1/(1+MSE))
    """
    accuracies = {}
    
    for task_idx, (_, F_test, _, y_test, _, _) in enumerate(tasks_data):
        loss = evaluate_model(model, F_test, y_test, task_idx)
        accuracy = 1.0 / (1.0 + loss)
        accuracies[task_idx] = accuracy
        
        if logger is not None:
            # Log accuracy for this eval task
            logger.log(f'accuracy_task{task_idx}', accuracy, training_exp, epoch)
            logger.log(f'test_loss_task{task_idx}', loss, training_exp, epoch)
    
    return accuracies
