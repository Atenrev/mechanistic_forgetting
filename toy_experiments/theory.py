"""Theoretical bound computations for continual learning.

This module implements the theoretical bounds from the paper,
including the exact loss change formula and spectral upper bounds.
"""

import numpy as np
from typing import Dict, List, Tuple


def compute_theoretical_bound(
    tasks_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]],
    phi: np.ndarray,
    head_weights: List[np.ndarray],
    task_A_idx: int,
    task_B_idx: int
) -> Tuple[float, float, Dict[str, float]]:
    """Compute the theoretical bound from [Old] Theorem 1 for task A after learning task B.

    Implements:
        - Exact ΔL^(A) from Eq. 9
        - Spectral upper bound from Eq. 10

    Args:
        tasks_data: List of tuples (F_train, F_test, y_train, y_test, beta, features)
        phi: Current encoder matrix of shape (m_dims, n_features)
        head_weights: List of head weight matrices per task
        task_A_idx: Index of the task being evaluated (affected task)
        task_B_idx: Index of the task that was just learned (interfering task)

    Returns:
        exact_loss_change: The exact ΔL^(A) from Eq. 9
        spectral_bound: The upper bound from Eq. 10
        components: Dict with alpha, v_A_norm, v_B_norm, Sigma_A_norm for analysis
    """
    # Extract data for both tasks
    F_train_A, _, _, _, beta_A, _ = tasks_data[task_A_idx]
    F_train_B, _, _, _, beta_B, _ = tasks_data[task_B_idx]

    # Flatten beta to (n_features,) for simplicity
    beta_A = np.asarray(beta_A)
    beta_B = np.asarray(beta_B)
    if beta_A.ndim > 1:
        beta_A = beta_A.mean(axis=1)
    if beta_B.ndim > 1:
        beta_B = beta_B.mean(axis=1)

    # Get head weights (average across heads if multi-head)
    w_A = head_weights[task_A_idx]
    w_B = head_weights[task_B_idx]
    if w_A.ndim > 1:
        w_A = w_A.mean(axis=0)
    if w_B.ndim > 1:
        w_B = w_B.mean(axis=0)

    # Compute empirical covariance matrices: Σ^(T) = E[f^(T) f^(T)^T]
    Sigma_A = F_train_A.T @ F_train_A / F_train_A.shape[0]
    Sigma_B = F_train_B.T @ F_train_B / F_train_B.shape[0]

    # Compute v^(T) = (Σ^(T))^† β^(T)
    v_A = np.linalg.pinv(Sigma_A, rcond=1e-10) @ beta_A
    v_B = np.linalg.pinv(Sigma_B, rcond=1e-10) @ beta_B

    # Compute α = (w^(A))^T w^(B) / ||w^(B)||^2
    alpha = (w_A.T @ w_B) / (np.linalg.norm(w_B) ** 2 + 1e-12)

    # Exact loss change (Eq. 9): ΔL^(A) = 1/2 ||α·v^(B) - v^(A)||²_{Σ^(A)}
    diff = alpha * v_B - v_A
    exact_loss_change = 0.5 * diff.T @ Sigma_A @ diff

    # Spectral bound (Eq. 10): ΔL^(A) ≤ 1/2 ||Σ^(A)||₂ (|α| ||v^(B)|| + ||v^(A)||)²
    Sigma_A_spectral_norm = np.linalg.norm(Sigma_A, ord=2)
    v_A_norm = np.linalg.norm(v_A)
    v_B_norm = np.linalg.norm(v_B)
    spectral_bound = 0.5 * Sigma_A_spectral_norm * (abs(alpha) * v_B_norm + v_A_norm) ** 2

    components = {
        'alpha': float(alpha),
        'v_A_norm': float(v_A_norm),
        'v_B_norm': float(v_B_norm),
        'Sigma_A_spectral_norm': float(Sigma_A_spectral_norm)
    }

    return float(exact_loss_change), float(spectral_bound), components


def compute_all_theoretical_bounds(
    tasks_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]],
    phi_snapshots: List[np.ndarray],
    models: List,
    n_tasks: int
) -> Dict[str, Dict[str, List]]:
    """Compute theoretical bounds for all task pairs across snapshots.

    Args:
        tasks_data: List of task data tuples
        phi_snapshots: List of Phi matrices at each training step
        models: List of model snapshots
        n_tasks: Number of tasks

    Returns:
        Dictionary mapping task pair keys to bound data
    """
    from toy_experiments.training import evaluate_model
    
    bounds: Dict[str, Dict[str, List]] = {}
    empirical_changes: Dict[str, List[float]] = {}

    for task_A_idx in range(n_tasks):
        for snapshot_idx in range(task_A_idx + 1, len(models)):
            task_B_idx = snapshot_idx - 1
            key = f"task_{task_A_idx}_after_{task_B_idx}"

            phi = phi_snapshots[snapshot_idx]
            head_weights = [models[snapshot_idx].get_head_weights(i) for i in range(n_tasks)]

            exact, bound, components = compute_theoretical_bound(
                tasks_data, phi, head_weights, task_A_idx, task_B_idx
            )

            if key not in bounds:
                bounds[key] = {'exact': [], 'bound': [], 'components': []}

            bounds[key]['exact'].append(exact)
            bounds[key]['bound'].append(bound)
            bounds[key]['components'].append(components)

            # Compute empirical loss change
            F_test_A = tasks_data[task_A_idx][1]
            y_test_A = tasks_data[task_A_idx][3]

            loss_at_A = evaluate_model(models[task_A_idx + 1], F_test_A, y_test_A, task_A_idx)
            loss_after_B = evaluate_model(models[snapshot_idx], F_test_A, y_test_A, task_A_idx)

            empirical_delta = float(loss_after_B) - float(loss_at_A)

            if key not in empirical_changes:
                empirical_changes[key] = []
            empirical_changes[key].append(empirical_delta)

    return {'theoretical_bounds': bounds, 'empirical_loss_change': empirical_changes}
