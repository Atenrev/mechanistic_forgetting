"""Intervention strategies for modifying model weights.

This module provides functions for applying various interventions
to model head weights during continual learning analysis.
"""

import numpy as np
import torch
from copy import deepcopy
from sklearn.linear_model import Ridge
from toy_experiments.model import FeatureReaderModel


def apply_intervention(
    model: FeatureReaderModel,
    task_idx: int,
    intervention: str,
    task_beta: np.ndarray,
    sigma: np.ndarray,
    gamma: np.ndarray,
    original_head_weights: np.ndarray,
    F_train: np.ndarray,
    y_train: np.ndarray,
) -> FeatureReaderModel:
    """Apply an intervention to modify model head weights.

    Args:
        model: The model to modify (will be deep copied)
        task_idx: Index of the task head to modify
        intervention: Type of intervention ('minimizer' or 'least_gamma')
        task_beta: Beta weights for the task
        sigma: Empirical covariance matrix
        gamma: Pre-computed gamma values from original model
        original_head_weights: Original head weights shape

    Returns:
        Modified copy of the model with updated head weights
    """
    model = deepcopy(model)
    phi = model.get_encoder_matrix()

    if intervention == 'minimizer':
        new_head_weights = compute_minimizer_weights(phi, sigma, task_beta)
    elif intervention == 'least_gamma':
        new_head_weights = compute_least_gamma_weights(
            phi, gamma, original_head_weights
        )
    elif intervention == "probe":
        activations = model.encoder(torch.FloatTensor(F_train).to(next(model.parameters()).device)).cpu().detach().numpy()
        
        clf = Ridge(alpha=1e-6, fit_intercept=False)
        clf.fit(activations, y_train)
        
        new_head_weights = clf.coef_
    else:
        raise ValueError(f"Unknown intervention type: {intervention}")

    with torch.no_grad():
        model.heads[task_idx].weight.copy_(
            torch.FloatTensor(new_head_weights).to(model.heads[task_idx].weight.device)
        )

    return model


def compute_minimizer_weights(
    phi: np.ndarray,
    sigma: np.ndarray,
    task_beta: np.ndarray,
) -> np.ndarray:
    """Compute theoretical minimizer for W given fixed Phi.

    Args:
        phi: Encoder matrix of shape (m_dims, n_features)
        sigma: Empirical covariance matrix
        task_beta: Beta weights for the task

    Returns:
        Optimal head weights of shape (n_heads, m_dims)
    """
    return task_beta.T @ phi.T @ np.linalg.pinv(phi @ sigma @ phi.T)


def compute_least_gamma_weights(
    phi: np.ndarray,
    gamma: np.ndarray,
    original_head_weights: np.ndarray,
) -> np.ndarray:
    """Compute head weights via least squares fit to gamma.

    Args:
        phi: Encoder matrix of shape (m_dims, n_features)
        gamma: Target gamma values of shape (n_features, n_heads)
        original_head_weights: Original weights for shape reference

    Returns:
        New head weights of shape (n_heads, m_dims)
    """
    new_head_weights = np.zeros_like(original_head_weights)
    for class_idx in range(original_head_weights.shape[0]):
        A = phi.T
        b = gamma[:, class_idx]
        new_head_weights[class_idx, :] = np.linalg.lstsq(A, b, rcond=None)[0]
    return new_head_weights
