"""Data generation utilities for continual learning experiments.

This module provides functions to generate synthetic data for tasks
with controlled activation patterns and sparsity.
"""

import numpy as np
from typing import List, Tuple


def generate_task_data(
    n_features: int,
    n_samples: int,
    task_beta: np.ndarray,
    activation_pattern: List[int],
    activation_sparsity: float = 0.9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate data for a single task with controlled activation patterns.

    Creates feature matrix F and targets y such that y ≈ F @ beta, with
    controlled sparsity and feature activation patterns.
    Targets y are normalized to have roughly Unit Variance (globally stationary).

    Args:
        n_features: Total number of features
        n_samples: Number of samples to generate
        task_beta: True coefficients of shape (n_features,) or (n_features, n_heads)
        activation_pattern: List of feature indices that are active for this task
        activation_sparsity: Probability that each feature is zeroed out (default 0.9)

    Returns:
        F: Feature matrix of shape (n_samples, n_features)
        y: Target values of shape (n_samples, n_heads), normalized to unit variance
        scaled_beta: The beta vector scaled to match the normalized targets
    """
    # Base random features from uniform distribution
    F = np.random.uniform(0.0, 1.0, (n_samples, n_features))

    # Apply sample-level sparsity mask
    sparsity_mask = (np.random.rand(n_samples, n_features) > activation_sparsity).astype(float)

    # Apply task-specific activation pattern
    activation_mask = np.zeros(n_features)
    activation_mask[activation_pattern] = 1.0

    # Combine masks
    F = F * sparsity_mask * activation_mask[None, :]

    # Ensure beta has shape (n_features, n_heads)
    beta = np.asarray(task_beta)
    if beta.ndim == 1:
        beta = beta.reshape(-1, 1)
    assert beta.shape[0] == n_features, "task_beta first dimension must equal n_features"

    # Use population covariance to derive stationary weights A.
    # satisfying E[f y^T] = beta in expectation (population level).
    p = 1.0 - activation_sparsity
    diag_val = p / 3.0
    off_diag_val = (p**2) / 4.0

    Sigma = np.full((n_features, n_features), off_diag_val)
    np.fill_diagonal(Sigma, diag_val)

    # Solve Sigma A = beta for A
    A = np.linalg.pinv(Sigma, rcond=1e-10) @ beta

    # Normalize A so that y = F @ A has Unit Variance in the GLOBAL case
    # (i.e. where all n features are active). This ensures that the mapping
    # f -> y is stationary across all tasks, regardless of which features are active.
    # Var(y_global) = sum_i sum_j A_i A_j Sigma_ij
    y_var_global = np.sum(A * (Sigma @ A), axis=0) # (n_heads,)
    y_std_global = np.sqrt(y_var_global) + 1e-12
    
    # Scale A and beta using the global standard deviation
    A_norm = A / y_std_global[None, :]
    beta_norm = beta / y_std_global[None, :]

    # Compute targets
    y = F @ A_norm  # shape (n_samples, n_heads)

    return F, y, beta_norm


def create_task_structure(
    n_tasks: int,
    n_features_per_task: int,
    total_features: int,
    overlap_type: float = 1.0,
    importance_sharing: float = 0.0,
    n_heads_per_task: int = 1,
) -> Tuple[List[List[int]], np.ndarray, List[List[int]]]:
    """Create feature assignments and importance vectors for tasks.

    Args:
        n_tasks: Number of tasks
        n_features_per_task: Features per task (for base assignment)
        total_features: Total number of features
        overlap_type: Float 0.0-1.0 controlling feature overlap (0=none/disjoint, 1=full/shared)
        importance_sharing: Float 0.0-1.0 controlling importance sharing (0=different, 1=shared)
        n_heads_per_task: Number of output heads per task

    Returns:
        feature_assignments: List of feature indices per task
        all_betas: Importance matrix of shape (total_features, n_heads_per_task)
        active_features_per_task: List of active feature indices per task
    """
    # Generate random importance weights
    all_betas = np.random.randn(total_features, n_heads_per_task)
    
    feature_assignments = []
    active_features_per_task = []

    for t in range(n_tasks):
        # Assign specific features to each task
        start_idx = t * n_features_per_task
        end_idx = min((t + 1) * n_features_per_task, total_features)
        task_features = list(range(start_idx, end_idx))
        feature_assignments.append(task_features)

        # Determine which features are active during training based on overlap
        # overlap_type = 0.0: only task-specific features (disjoint)
        # overlap_type = 1.0: all features (full overlap)
        # overlap_type = 0.5: task features + 50% of other features
        if overlap_type == 0.0:
            active_features = task_features
        elif overlap_type == 1.0:
            active_features = list(range(total_features))
        else:
            # Intermediate overlap: include task features + a fraction of other features
            other_features = [f for f in range(total_features) if f not in task_features]
            n_other_to_include = int(len(other_features) * overlap_type)
            # Randomly sample other features to include
            np.random.seed(42 + t)  # Deterministic but different per task
            selected_other = np.random.choice(other_features, n_other_to_include, replace=False).tolist()
            active_features = sorted(task_features + selected_other)
        active_features_per_task.append(active_features)

    return feature_assignments, all_betas, active_features_per_task


def create_task_beta(
    task_features: List[int],
    all_betas: np.ndarray,
    total_features: int,
    importance_sharing: float = 0.0,
) -> np.ndarray:
    """Create the beta vector for a specific task.

    Args:
        task_features: Feature indices assigned to this task
        all_betas: Full importance matrix
        total_features: Total number of features
        importance_sharing: Float 0.0-1.0 (0=different/task-specific, 1=shared)

    Returns:
        task_beta: Importance vector for this task
    """
    n_heads = all_betas.shape[1] if all_betas.ndim > 1 else 1
    other_features = [f for f in range(total_features) if f not in task_features]
    
    if importance_sharing == 0.0:
        # Fully different: only task-specific features have importance
        task_beta = np.zeros((total_features, n_heads))
        task_beta[task_features, :] = all_betas[task_features, :]
        # The rest are ANTIALIGNED
        task_beta[other_features, :] = -all_betas[other_features, :]
    elif importance_sharing == 1.0:
        # Fully shared: all features have importance
        task_beta = all_betas.copy()
    else:
        # Intermediate: blend between task-specific and shared
        task_specific = np.zeros((total_features, n_heads))
        task_specific[task_features, :] = all_betas[task_features, :]
        task_specific[other_features, :] = -all_betas[other_features, :]
        shared = all_betas.copy()
        task_beta = importance_sharing * shared + (1 - importance_sharing) * task_specific
    
    return task_beta
