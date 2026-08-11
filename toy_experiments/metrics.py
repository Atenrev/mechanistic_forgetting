"""Metrics computation for continual learning analysis.

This module provides functions for computing various metrics including:
- Capacity and capacity norm
- Gamma (importance) metrics
- Feature norms
- Accuracy (as 1/(1+MSE)) for tasks
- MSE for tasks
"""

import numpy as np
import torch
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from toy_experiments.model import FeatureReaderModel
from toy_experiments.training import evaluate_model


def compute_importance_metrics(
    Phi: np.ndarray,
    betas: np.ndarray,
    w: np.ndarray
) -> np.ndarray:
    """Compute importance metrics I_i = beta_i * gamma_i.

    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        betas: Importance weights of shape (n_features,)
        w: Head weights of shape (m_dims,) or (n_heads, m_dims)

    Returns:
        Importance values of shape (n_features,) or (n_features, n_heads)
    """
    gamma = Phi.T.dot(w.T)
    return betas * gamma


def compute_capacity(Phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature capacity C_i = ||Phi_i||^2 / ||G_i||^2.

    The capacity measures how much of a feature's representation is
    preserved after encoding.

    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)

    Returns:
        C: Capacity values of shape (n_features,)
        G: Gram matrix Phi.T @ Phi of shape (n_features, n_features)
    """
    G = Phi.T.dot(Phi)
    num = np.square(np.diag(G))
    denom = np.sum(np.square(G), axis=1)
    denom = np.where(denom == 0, 1e-12, denom)
    C = num / denom
    if np.nan in C:
        print("Warning: NaN values in capacity computation. Check for zero norms.")
    return C, G


def compute_capacity_norm(Phi: np.ndarray) -> np.ndarray:
    """Compute normalized capacity using cosine similarity.

    Computes 1 / sum(cos_sim^2) per feature using normalized columns of Phi.

    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)

    Returns:
        Normalized capacity values of shape (n_features,)
    """
    col_norms = np.linalg.norm(Phi, axis=0) + 1e-12
    normalized = Phi / col_norms[None, :]
    cos = normalized.T.dot(normalized)
    denom = np.sum(cos ** 2, axis=1) + 1e-12
    return 1.0 / denom


def compute_feature_norms(Phi: np.ndarray) -> np.ndarray:
    """Compute column norms of the encoder matrix.
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        
    Returns:
        Norms of shape (n_features,)
    """
    return np.linalg.norm(Phi, axis=0)


def compute_gamma(Phi: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Compute gamma values (feature importance through head).
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        W: Head weights of shape (n_heads, m_dims)
        
    Returns:
        Gamma values of shape (n_features, n_heads)
    """
    return Phi.T.dot(W.T)


def compute_effective_rank(X: np.ndarray, eps: float = 1e-12) -> float:
    """Compute the effective rank of a matrix X.
    
    Effective rank is defined as exp(H(p)), where H is the Shannon entropy
    of the normalized singular values p_i = sigma_i / sum(sigma_j).
    
    Args:
        X: Matrix of shape (n_samples, d)
        eps: Numerical stability constant
        
    Returns:
        Effective rank (scalar)
    """
    if X.size == 0:
        return 0.0
    
    # SVD
    try:
        _, s, _ = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return 0.0
    
    # Normalize singular values
    s_sum = np.sum(s)
    if s_sum < eps:
        return 0.0
    
    p = s / s_sum
    # Entropy
    entropy = -np.sum(p * np.log(p + eps))
    return float(np.exp(entropy))


def compute_linear_cka(X: np.ndarray, Y: np.ndarray, eps: float = 1e-12) -> float:
    """Compute linear CKA between two representation matrices.

    Args:
        X: Matrix of shape (n_samples, d_x)
        Y: Matrix of shape (n_samples, d_y)
        eps: Numerical stability constant

    Returns:
        Scalar linear CKA similarity in [0, 1] (up to numerical precision)
    """
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"X and Y must have same number of samples, got {X.shape[0]} and {Y.shape[0]}"
        )

    X_centered = X - np.mean(X, axis=0, keepdims=True)
    Y_centered = Y - np.mean(Y, axis=0, keepdims=True)

    cross_cov = X_centered.T.dot(Y_centered)
    hsic_xy = np.sum(cross_cov ** 2)
    hsic_xx = np.sum((X_centered.T.dot(X_centered)) ** 2)
    hsic_yy = np.sum((Y_centered.T.dot(Y_centered)) ** 2)

    denom = np.sqrt(max(hsic_xx, eps) * max(hsic_yy, eps))
    return float(hsic_xy / max(denom, eps))


# =============================================================================
# Per-Task Metric Functions (for single-step evaluation)
# =============================================================================

def compute_task_capacity(
    Phi: np.ndarray,
    feature_indices: List[int],
    features_active: List[int]
) -> float:
    """Compute mean capacity for a specific task's features.
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        feature_indices: Indices of features assigned to this task
        features_active: Indices of features active during training for this task
        
    Returns:
        Mean capacity for the task's features
    """
    if not feature_indices:
        return 0.0
    C, _ = compute_capacity(Phi[:, features_active])
    feature_indices_in_active = [features_active.index(f) for f in feature_indices if f in features_active]
    return float(np.mean(C[feature_indices_in_active]))


def compute_task_capacity_norm(
    Phi: np.ndarray,
    feature_indices: List[int],
    features_active: List[int]
) -> float:
    """Compute mean normalized capacity for a specific task's features.
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        feature_indices: Indices of features assigned to this task
        features_active: Indices of features active during training for this task
        
    Returns:
        Mean normalized capacity for the task's features
    """
    if not feature_indices:
        return 0.0
    Cnorm = compute_capacity_norm(Phi[:, features_active])
    feature_indices_in_active = [features_active.index(f) for f in feature_indices if f in features_active]
    return float(np.mean(Cnorm[feature_indices_in_active]))


def compute_task_capacity_inter(
    Phi: np.ndarray,
    feature_indices: List[int],
    features_active: List[int]
) -> float:
    """Compute mean capacity for a specific task's features, considering only inter-task interference.
    
    Inter-task interference excludes features from the same task (class).
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        feature_indices: Indices of features assigned to this task
        features_active: Indices of features active during training for this task
        
    Returns:
        Mean inter-task capacity for the task's features
    """
    if not feature_indices:
        return 0.0
    
    Phi_active = Phi[:, features_active]
    G = Phi_active.T.dot(Phi_active)
    
    task_indices_in_active = [features_active.index(f) for f in feature_indices if f in features_active]
    if not task_indices_in_active:
        return 0.0
        
    capacities = []
    for i_in_active in task_indices_in_active:
        num = G[i_in_active, i_in_active]**2
        
        # denom = num + sum_{j in active, j not in feature_indices} (Phi_i^T Phi_j)^2
        row_sq_sum = np.sum(G[i_in_active, :]**2)
        
        # Interference from same task features (excluding self)
        interference_same_task = 0.0
        for j_in_active in task_indices_in_active:
            if j_in_active != i_in_active:
                interference_same_task += G[i_in_active, j_in_active]**2
        
        denom = row_sq_sum - interference_same_task
        denom = max(denom, 1e-12)
        capacities.append(num / denom)
        
    return float(np.mean(capacities))


def compute_task_capacity_norm_inter(
    Phi: np.ndarray,
    feature_indices: List[int],
    features_active: List[int]
) -> float:
    """Compute mean normalized capacity for a specific task's features, considering only inter-task interference.
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        feature_indices: Indices of features assigned to this task
        features_active: Indices of features active during training for this task
        
    Returns:
        Mean inter-task normalized capacity for the task's features
    """
    if not feature_indices:
        return 0.0
        
    col_norms = np.linalg.norm(Phi[:, features_active], axis=0) + 1e-12
    normalized = Phi[:, features_active] / col_norms[None, :]
    cos = normalized.T.dot(normalized)
    
    task_indices_in_active = [features_active.index(f) for f in feature_indices if f in features_active]
    if not task_indices_in_active:
        return 0.0
        
    capacities = []
    for i_in_active in task_indices_in_active:
        # denom = 1 + sum_{j in active, j not in feature_indices} cos_ij^2
        row_sq_sum = np.sum(cos[i_in_active, :]**2)
        
        interference_same_task = 0.0
        for j_in_active in task_indices_in_active:
            if j_in_active != i_in_active:
                interference_same_task += cos[i_in_active, j_in_active]**2
                
        denom = row_sq_sum - interference_same_task
        denom = max(denom, 1e-12)
        capacities.append(1.0 / denom)
        
    return float(np.mean(capacities))


def compute_task_readout_capacity(
    Phi: np.ndarray,
    feature_indices: List[int],
    Sigma: np.ndarray
) -> float:
    """Compute readout-weighted capacity: C_i = (Phi_i^T Phi_i)^2 / sum_j (Phi_i^T Phi_j)^2 * Sigma_ij.
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        feature_indices: Indices of features assigned to this task
        Sigma: Feature covariance matrix for this task, shape (n_features, n_features)
        
    Returns:
        Mean readout-weighted capacity for the task's features
    """
    if not feature_indices:
        return 0.0
        
    G = Phi.T.dot(Phi) # (n_features, n_features)
    G_sq = G ** 2
    
    # Denominator: sum_j G_ij^2 * Sigma_ij
    # For each i in feature_indices, we compute sum_j G_ij^2 * Sigma_ij
    denom_all = np.sum(G_sq * Sigma, axis=1)
    num_all = np.diag(G) ** 2
    
    # Avoid division by zero
    denom_all = np.where(denom_all == 0, 1e-12, denom_all)
    C_readout = num_all / denom_all
    
    return float(np.mean(C_readout[feature_indices]))


def compute_task_norm(
    Phi: np.ndarray,
    feature_indices: List[int]
) -> float:
    """Compute mean feature norm for a specific task's features.
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        feature_indices: Indices of features assigned to this task
        
    Returns:
        Mean norm for the task's features
    """
    if not feature_indices:
        return 0.0
    norms = compute_feature_norms(Phi)
    return float(np.mean(norms[feature_indices]))


def compute_task_gamma(
    Phi: np.ndarray,
    W: np.ndarray,
    feature_indices: List[int]
) -> float:
    """Compute mean absolute gamma for a specific task's features.
    
    Args:
        Phi: Encoder matrix of shape (m_dims, n_features)
        W: Head weights of shape (n_heads, m_dims)
        feature_indices: Indices of features assigned to this task
        
    Returns:
        Mean absolute gamma for the task's features
    """
    if not feature_indices:
        return 0.0
    gammas = compute_gamma(Phi, W)
    return float(np.mean(np.abs(gammas[feature_indices, :])))


def compute_task_accuracy(
    model: FeatureReaderModel,
    F_test: np.ndarray,
    y_test: np.ndarray,
    task_idx: int
) -> float:
    """Compute accuracy (1/(1+MSE)) for a specific task.
    
    Args:
        model: The trained model
        F_test: Test features
        y_test: Test targets
        task_idx: Task index
        
    Returns:
        Accuracy value (1/(1+MSE))
    """
    loss = evaluate_model(model, F_test, y_test, task_idx)
    return 1.0 / (1.0 + loss)


def compute_task_mse(
    model: FeatureReaderModel,
    F_test: np.ndarray,
    y_test: np.ndarray,
    task_idx: int
) -> float:
    """Compute MSE for a specific task.
    
    Args:
        model: The trained model
        F_test: Test features
        y_test: Test targets
        task_idx: Task index
        
    Returns:
        MSE value
    """
    return float(evaluate_model(model, F_test, y_test, task_idx))


# =============================================================================
# Evolution Functions (for backward compatibility and batch analysis)
# =============================================================================

def compute_capacities_evolution_filtered(
    phi_snapshots: List[np.ndarray],
    feature_assignments: List[List[int]],
    features_active_per_task: List[List[int]]
) -> Dict[int, List[float]]:
    """Compute capacity evolution per task limited to assigned features.

    Args:
        phi_snapshots: List of Phi matrices at each training step
        feature_assignments: List of feature indices per task
        features_active_per_task: List of active feature indices per task

    Returns:
        Dictionary mapping task_idx to list of mean capacities per snapshot
    """
    per_task: Dict[int, List[float]] = {}

    for task_idx, feat_idxs in enumerate(feature_assignments):
        means = []
        for Phi in phi_snapshots:
            means.append(compute_task_capacity(Phi, feat_idxs, features_active_per_task[task_idx]))
        per_task[task_idx] = means

    return per_task


def compute_capacity_norms_evolution_filtered(
    phi_snapshots: List[np.ndarray],
    feature_assignments: List[List[int]],
    features_active_per_task: List[List[int]]
) -> Dict[int, List[float]]:
    """Compute normalized capacity evolution per task.

    Args:
        phi_snapshots: List of Phi matrices at each training step
        feature_assignments: List of feature indices per task
        features_active_per_task: List of active feature indices per task

    Returns:
        Dictionary mapping task_idx to list of mean capacity norms per snapshot
    """
    per_task: Dict[int, List[float]] = {}

    for task_idx, feat_idxs in enumerate(feature_assignments):
        means = []
        for Phi in phi_snapshots:
            means.append(compute_task_capacity_norm(Phi, feat_idxs, features_active_per_task[task_idx]))
        per_task[task_idx] = means

    return per_task


def compute_capacities_inter_evolution_filtered(
    phi_snapshots: List[np.ndarray],
    feature_assignments: List[List[int]],
    features_active_per_task: List[List[int]]
) -> Dict[int, List[float]]:
    """Compute inter-task capacity evolution per task.

    Args:
        phi_snapshots: List of Phi matrices at each training step
        feature_assignments: List of feature indices per task
        features_active_per_task: List of active feature indices per task

    Returns:
        Dictionary mapping task_idx to list of mean inter-task capacities per snapshot
    """
    per_task: Dict[int, List[float]] = {}

    for task_idx, feat_idxs in enumerate(feature_assignments):
        means = []
        for Phi in phi_snapshots:
            means.append(compute_task_capacity_inter(Phi, feat_idxs, features_active_per_task[task_idx]))
        per_task[task_idx] = means

    return per_task


def compute_capacity_norms_inter_evolution_filtered(
    phi_snapshots: List[np.ndarray],
    feature_assignments: List[List[int]],
    features_active_per_task: List[List[int]]
) -> Dict[int, List[float]]:
    """Compute inter-task normalized capacity evolution per task.

    Args:
        phi_snapshots: List of Phi matrices at each training step
        feature_assignments: List of feature indices per task
        features_active_per_task: List of active feature indices per task

    Returns:
        Dictionary mapping task_idx to list of mean inter-task capacity norms per snapshot
    """
    per_task: Dict[int, List[float]] = {}

    for task_idx, feat_idxs in enumerate(feature_assignments):
        means = []
        for Phi in phi_snapshots:
            means.append(compute_task_capacity_norm_inter(Phi, feat_idxs, features_active_per_task[task_idx]))
        per_task[task_idx] = means

    return per_task


def compute_capacities_readout_evolution_filtered(
    phi_snapshots: List[np.ndarray],
    feature_assignments: List[List[int]],
    tasks_sigma: List[np.ndarray]
) -> Dict[int, List[float]]:
    """Compute readout-weighted capacity evolution per task.

    Args:
        phi_snapshots: List of Phi matrices at each training step
        feature_assignments: List of feature indices per task
        tasks_sigma: List of covariance matrices for each task

    Returns:
        Dictionary mapping task_idx to list of mean readout capacities per snapshot
    """
    per_task: Dict[int, List[float]] = {}

    for task_idx, feat_idxs in enumerate(feature_assignments):
        means = []
        Sigma = tasks_sigma[task_idx]
        for Phi in phi_snapshots:
            means.append(compute_task_readout_capacity(Phi, feat_idxs, Sigma))
        per_task[task_idx] = means

    return per_task


def compute_gamma_evolution_filtered(
    phi_snapshots: List[np.ndarray],
    head_weights: List[np.ndarray],
    feature_assignments: List[List[int]]
) -> Dict[int, List[float]]:
    """Compute gamma (feature importance) evolution per task.

    Args:
        phi_snapshots: List of Phi matrices at each training step
        head_weights: List of head weight matrices per task
        feature_assignments: List of feature indices per task

    Returns:
        Dictionary mapping task_idx to list of mean absolute gamma per snapshot
    """
    gamma_per_head: Dict[int, List[float]] = {}

    for t_idx, W in enumerate(head_weights):
        feat_idxs = feature_assignments[t_idx] if t_idx < len(feature_assignments) else []
        per_snap = []

        for Phi in phi_snapshots:
            per_snap.append(compute_task_gamma(Phi, W, feat_idxs))

        gamma_per_head[t_idx] = per_snap

    return gamma_per_head


def compute_norms_evolution_filtered(
    phi_snapshots: List[np.ndarray],
    feature_assignments: List[List[int]]
) -> Dict[int, List[float]]:
    """Compute feature norm evolution per task.

    Args:
        phi_snapshots: List of Phi matrices at each training step
        feature_assignments: List of feature indices per task

    Returns:
        Dictionary mapping task_idx to list of mean norms per snapshot
    """
    norms_per_task: Dict[int, List[float]] = {}

    for task_idx, feat_idxs in enumerate(feature_assignments):
        per_snap = []
        for Phi in phi_snapshots:
            per_snap.append(compute_task_norm(Phi, feat_idxs))
        norms_per_task[task_idx] = per_snap

    return norms_per_task


def _compute_model_metric_evolution(
    models: List[FeatureReaderModel],
    tasks_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]],
    metric_func: Any,
    intervention: Optional[str] = None,
) -> Dict[int, List[float]]:
    """Helper to compute metric evolution across model snapshots with optional interventions."""
    # Import here to avoid circular dependency
    from toy_experiments.interventions import apply_intervention
    
    n_tasks = len(tasks_data)
    results_per_task: Dict[int, List[float]] = {t: [] for t in range(n_tasks)}

    for task_idx, (F_train, F_test, y_train, y_test, task_beta, _) in enumerate(tasks_data):
        original_head_weights = models[task_idx + 1].get_head_weights(task_idx)
        gamma = models[task_idx + 1].get_encoder_matrix().T.dot(original_head_weights.T)
        sigma = F_train.T.dot(F_train) / max(1, F_train.shape[0])
        tb = np.asarray(task_beta)
        if tb.ndim == 1:
            tb = tb[:, None]

        for m_id, model in enumerate(models):
            if intervention and m_id > 0:
                model = apply_intervention(
                    model=model,
                    task_idx=task_idx,
                    intervention=intervention,
                    task_beta=tb,
                    sigma=sigma,
                    gamma=gamma,
                    original_head_weights=original_head_weights,
                    F_train=F_train,
                    y_train=y_train
                )

            results_per_task[task_idx].append(metric_func(model, F_test, y_test, task_idx))

    return results_per_task


def compute_accuracy_evolution(
    models: List[FeatureReaderModel],
    tasks_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]],
    intervention: Optional[str] = None,
) -> Dict[int, List[float]]:
    """Compute accuracy evolution across model snapshots.

    Accuracy is defined as 1 / (1 + MSE) for interpretability.

    Args:
        models: List of model snapshots at each training step
        tasks_data: List of tuples (F_train, F_test, y_train, y_test, task_beta, task_features)
        intervention: Optional intervention type ('minimizer' or 'least_gamma')

    Returns:
        Dictionary mapping task_idx to list of accuracies per snapshot
    """
    return _compute_model_metric_evolution(
        models, tasks_data, compute_task_accuracy, intervention
    )


def compute_mse_evolution(
    models: List[FeatureReaderModel],
    tasks_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[int]]],
    intervention: Optional[str] = None,
) -> Dict[int, List[float]]:
    """Compute MSE evolution across model snapshots.

    Args:
        models: List of model snapshots at each training step
        tasks_data: List of tuples (F_train, F_test, y_train, y_test, task_beta, task_features)
        intervention: Optional intervention type ('minimizer' or 'least_gamma')

    Returns:
        Dictionary mapping task_idx to list of MSE values per snapshot
    """
    return _compute_model_metric_evolution(
        models, tasks_data, compute_task_mse, intervention
    )


def compute_cka_evolution(
    models: List[FeatureReaderModel],
    tasks_data: List[Tuple],
    max_reference_samples: int = 2000,
) -> Tuple[Dict[int, List[float]], Dict[int, List[float]]]:
    """Compute CKA trajectories anchored at each task snapshot.

    For each task T:
    - baseline model is snapshot after learning T
    - compare baseline to snapshots after each later task S>=T

    Returns:
        cka_within_task: reference data is task-T test set only
        cka_cross_task: reference data is pooled test data from tasks <= T
    """
    if len(models) < 2:
        return {}, {}

    def _prepare_reference(features: np.ndarray, rng_seed: int, device: torch.device) -> torch.Tensor:
        if features.shape[0] > max_reference_samples:
            rng = np.random.default_rng(rng_seed)
            indices = rng.choice(features.shape[0], max_reference_samples, replace=False)
            features = features[indices]
        return torch.as_tensor(features, dtype=torch.float32).to(device)

    cka_within_task: Dict[int, List[float]] = {}
    cka_cross_task: Dict[int, List[float]] = {}

    with torch.no_grad():
        n_tasks = len(tasks_data)
        for task_idx in range(n_tasks):
            baseline_model = models[task_idx + 1]  # snapshot after learning task_idx
            baseline_model.eval()
            device = next(baseline_model.parameters()).device

            # Within-task reference: task T only
            current_task_features = tasks_data[task_idx][1]
            within_ref = _prepare_reference(current_task_features, rng_seed=1000 + task_idx, device=device)
            baseline_within = baseline_model.encoder(within_ref).cpu().numpy()

            within_traj: List[float] = []
            for later_task in range(task_idx, n_tasks):
                later_model = models[later_task + 1]
                later_model.eval()
                later_within = later_model.encoder(within_ref).cpu().numpy()
                within_traj.append(compute_linear_cka(baseline_within, later_within))
            cka_within_task[task_idx] = within_traj

            # Cross-task reference: pooled tasks seen up to T
            pooled_features = np.vstack([tasks_data[t][1] for t in range(task_idx + 1)])
            cross_ref = _prepare_reference(pooled_features, rng_seed=2000 + task_idx, device=device)
            baseline_cross = baseline_model.encoder(cross_ref).cpu().numpy()

            cross_traj: List[float] = []
            for later_task in range(task_idx, n_tasks):
                later_model = models[later_task + 1]
                later_model.eval()
                later_cross = later_model.encoder(cross_ref).cpu().numpy()
                cross_traj.append(compute_linear_cka(baseline_cross, later_cross))
            cka_cross_task[task_idx] = cross_traj

    return cka_within_task, cka_cross_task


def compute_arrangement_distortion_evolution(
    phi_snapshots: List[np.ndarray],
    features_active_per_task: List[List[int]],
) -> Dict[int, List[float]]:
    """Compute arrangement distortion evolution anchored at each task snapshot.
    
    Arrangement Distortion = || G_after_S - G_after_T ||_F 
    where G = Phi^T Phi restricted to features active in task T,
    and ||.||_F is the Frobenius norm.
    
    For each task T:
    - baseline G is after learning task T (snapshot index T+1)
    - compare to G after each later task S >= T
    """
    if len(phi_snapshots) < 2:
        return {}
        
    n_snapshots = len(phi_snapshots)
    n_tasks = n_snapshots - 1
    
    distortion: Dict[int, List[float]] = {}
    
    for task_idx in range(n_tasks):
        active_features = features_active_per_task[task_idx]
        baseline_phi = phi_snapshots[task_idx + 1][:, active_features]
        baseline_G = baseline_phi.T.dot(baseline_phi)
        
        traj: List[float] = []
        for later_snapshot_idx in range(task_idx + 1, n_snapshots):
            current_phi = phi_snapshots[later_snapshot_idx][:, active_features]
            current_G = current_phi.T.dot(current_phi)
            
            diff = current_G - baseline_G
            val = np.linalg.norm(diff, ord='fro')
            traj.append(float(val))
            
        distortion[task_idx] = traj
        
    return distortion


def compute_effective_rank_evolution(
    models: List[FeatureReaderModel],
    tasks_data: List[Tuple],
    max_reference_samples: int = 2000,
) -> Dict[int, List[float]]:
    """Compute effective rank trajectories for each task's representations.

    For each task T:
    - computes effective rank of T's test data embeddings
    - tracks this value across all subsequent model snapshots S>=T
    """
    if len(models) < 2:
        return {}

    effective_rank: Dict[int, List[float]] = {}

    with torch.no_grad():
        n_tasks = len(tasks_data)
        for task_idx in range(n_tasks):
            current_task_features = tasks_data[task_idx][1]
            device = next(models[0].parameters()).device
            
            # Prepare reference data
            if current_task_features.shape[0] > max_reference_samples:
                rng = np.random.default_rng(1000 + task_idx)
                indices = rng.choice(current_task_features.shape[0], max_reference_samples, replace=False)
                features = current_task_features[indices]
            else:
                features = current_task_features
            
            ref_data = torch.as_tensor(features, dtype=torch.float32).to(device)

            traj: List[float] = []
            for snapshot_idx in range(task_idx + 1, n_tasks + 1):
                model = models[snapshot_idx]
                model.eval()
                activations = model.encoder(ref_data).cpu().numpy()
                traj.append(compute_effective_rank(activations))
            
            effective_rank[task_idx] = traj
