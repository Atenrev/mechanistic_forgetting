"""Experiment orchestration for continual learning simulations.

This module provides functions to run complete continual learning
experiments with configurable parameters and integrated metrics logging.
"""

import numpy as np
import torch
from copy import deepcopy
from sklearn.model_selection import train_test_split
from typing import Any, Callable, Dict, List, Optional, Tuple

from toy_experiments.model import FeatureReaderModel
from toy_experiments.data import generate_task_data, create_task_beta
from toy_experiments.training import train_model, evaluate_model
from toy_experiments.logging import MetricsLogger
from toy_experiments.metrics import (
    compute_task_capacity,
    compute_task_capacity_norm,
    compute_task_capacity_inter,
    compute_task_capacity_norm_inter,
    compute_task_readout_capacity,
    compute_task_gamma,
    compute_task_norm,
    compute_task_accuracy,
    compute_task_mse,
    # Evolution functions for backward compatibility
    compute_capacities_evolution_filtered,
    compute_capacity_norms_evolution_filtered,
    compute_capacities_inter_evolution_filtered,
    compute_capacity_norms_inter_evolution_filtered,
    compute_capacities_readout_evolution_filtered,
    compute_arrangement_distortion_evolution,
    compute_gamma_evolution_filtered,
    compute_norms_evolution_filtered,
    compute_accuracy_evolution,
    compute_mse_evolution,
    compute_cka_evolution,
    compute_effective_rank_evolution,
    compute_effective_rank,
)
from toy_experiments.theory import compute_theoretical_bound


def initialize_model_heads(
    model: FeatureReaderModel,
    alpha: float,
    n_tasks: int,
    n_heads_per_task: int,
    m_dims: int
) -> None:
    """Initialize model heads with controlled angles between consecutive heads.

    Args:
        model: The model to initialize
        alpha: Cosine similarity between consecutive heads
        n_tasks: Number of tasks
        n_heads_per_task: Number of heads per task
        m_dims: Embedding dimension
    """
    for h in range(n_heads_per_task):
        w_prev = None
        for t in range(n_tasks):
            if t == 0:
                w_prev = np.random.randn(m_dims)
                w_prev = w_prev / (np.linalg.norm(w_prev) + 1e-12)

            with torch.no_grad():
                rand_vec = np.random.randn(m_dims)
                rand_vec = rand_vec - rand_vec.dot(w_prev) * w_prev
                rand_vec = rand_vec / (np.linalg.norm(rand_vec) + 1e-12)
                w_new = alpha * w_prev + np.sqrt(1 - alpha ** 2) * rand_vec
                w_new = w_new / (np.linalg.norm(w_new) + 1e-12)
                model.heads[t].weight[h, :].copy_(
                    torch.FloatTensor(w_new).to(model.heads[t].weight.device)
                )
                w_prev = w_new


def create_metric_callbacks(
    model: FeatureReaderModel,
    tasks_data: List[Tuple],
    feature_assignments: List[List[int]],
    features_active_per_task: List[List[int]],
    current_task: int,
    n_tasks: int
) -> Dict[str, Callable[[], float]]:
    """Create callback functions for computing metrics during training.
    
    Args:
        model: The model being trained
        tasks_data: List of task data tuples
        feature_assignments: List of feature indices per task
        current_task: Index of the current training task
        n_tasks: Total number of tasks
        
    Returns:
        Dictionary mapping metric names to callback functions
    """
    callbacks = {}
    
    # Add capacity, capacity_norm, and norm metrics for each task
    for task_idx in range(n_tasks):
        feat_idxs = feature_assignments[task_idx] if task_idx < len(feature_assignments) else []
        feat_acts = features_active_per_task[task_idx] if task_idx < len(features_active_per_task) else []
        
        # Capacity for this task's features
        def make_capacity_cb(fi=feat_idxs, fa=feat_acts):
            return lambda: compute_task_capacity(model.get_encoder_matrix(), fi, fa)
        callbacks[f'capacity_task{task_idx}'] = make_capacity_cb()
        
        # Capacity norm for this task's features
        def make_capacity_norm_cb(fi=feat_idxs, fa=feat_acts):
            return lambda: compute_task_capacity_norm(model.get_encoder_matrix(), fi, fa)
        callbacks[f'capacity_norm_task{task_idx}'] = make_capacity_norm_cb()

        # Empirical Sigma for readout capacity
        F_train = tasks_data[task_idx][0]
        Sigma = F_train.T @ F_train / max(1, F_train.shape[0])

        # Readout capacity for this task's features
        def make_capacity_readout_cb(fi=feat_idxs, s=Sigma):
            return lambda: compute_task_readout_capacity(model.get_encoder_matrix(), fi, s)
        callbacks[f'capacity_readout_task{task_idx}'] = make_capacity_readout_cb()
        
        # Feature norms for this task's features
        def make_norm_cb(fi=feat_idxs):
            return lambda: compute_task_norm(model.get_encoder_matrix(), fi)
        callbacks[f'norm_task{task_idx}'] = make_norm_cb()
    
    # Add gamma metrics for tasks that have been trained (have head weights)
    for task_idx in range(current_task + 1):
        feat_idxs = feature_assignments[task_idx] if task_idx < len(feature_assignments) else []
        
        def make_gamma_cb(ti=task_idx, fi=feat_idxs):
            return lambda: compute_task_gamma(
                model.get_encoder_matrix(),
                model.get_head_weights(ti),
                fi
            )
        callbacks[f'gamma_task{task_idx}'] = make_gamma_cb()
    
    # Add accuracy and effective_rank metrics for all tasks that have been seen
    for task_idx in range(current_task + 1):
        _, F_test, _, y_test, _, _ = tasks_data[task_idx]
        
        def make_acc_cb(m=model, ft=F_test, yt=y_test, ti=task_idx):
            return lambda: compute_task_accuracy(m, ft, yt, ti)
        callbacks[f'accuracy_task{task_idx}'] = make_acc_cb()

        def make_mse_cb(m=model, ft=F_test, yt=y_test, ti=task_idx):
            return lambda: compute_task_mse(m, ft, yt, ti)
        callbacks[f'mse_task{task_idx}'] = make_mse_cb()

        def make_erank_cb(m=model, ft=F_test):
            def erank_cb():
                device = next(m.parameters()).device
                with torch.no_grad():
                    f_torch = torch.as_tensor(ft, dtype=torch.float32).to(device)
                    # Limit samples for speed during training callbacks if needed,
                    # but for now using all test samples.
                    activations = m.encoder(f_torch).cpu().numpy()
                    return compute_effective_rank(activations)
            return erank_cb
        callbacks[f'effective_rank_task{task_idx}'] = make_erank_cb()
    
    return callbacks


def _generate_all_task_data(
    n_tasks: int,
    n_features_per_task: int,
    total_features: int,
    n_samples: int,
    overlap_type: float,
    importance_sharing: float,
    n_heads_per_task: int
) -> Tuple[List[Tuple], List[List[int]], List[List[int]]]:
    """Generate data for all tasks.

    Args:
        overlap_type: Float 0.0-1.0 (0=none/disjoint, 1=full/shared)
        importance_sharing: Float 0.0-1.0 (0=different, 1=shared)

    Returns:
        tasks_data: List of (F_train, F_test, y_train, y_test, task_beta, task_features)
        feature_assignments: List of feature indices per task
    """
    tasks_data = []
    feature_assignments = []
    active_features_per_task = []
    all_betas = np.random.randn(total_features, n_heads_per_task)

    for t in range(n_tasks):
        # Assign features to this task
        start_idx = t * n_features_per_task
        end_idx = min((t + 1) * n_features_per_task, total_features)
        task_features = list(range(start_idx, end_idx))
        feature_assignments.append(task_features)

        # Determine active features based on overlap
        if overlap_type == 0.0:
            active_features = task_features
        elif overlap_type == 1.0:
            active_features = list(range(total_features))
        else:
            # Intermediate overlap
            other_features = [f for f in range(total_features) if f not in task_features]
            n_other_to_include = int(len(other_features) * overlap_type)
            np.random.seed(42 + t)
            selected_other = np.random.choice(other_features, n_other_to_include, replace=False).tolist()
            active_features = sorted(task_features + selected_other)
            
        active_features_per_task.append(active_features)

        # Create task-specific importance
        task_beta = create_task_beta(
            task_features, all_betas, total_features, importance_sharing
        )

        # Generate and split data
        F, y, task_beta_scaled = generate_task_data(
            total_features, n_samples, task_beta, active_features
        )
        F_train, F_test, y_train, y_test = train_test_split(
            F, y, test_size=0.2, random_state=t
        )
        tasks_data.append((F_train, F_test, y_train, y_test, task_beta_scaled, task_features))

    return tasks_data, feature_assignments, active_features_per_task


def _run_training_loop(
    model: FeatureReaderModel,
    tasks_data: List[Tuple],
    feature_assignments: List[List[int]],
    features_active_per_task: List[List[int]],
    n_epochs: int,
    train_heads: bool,
    n_tasks: int,
    logger: Optional[MetricsLogger] = None,
    log_interval: int = 10,
    training_mode: str = 'sequential',
    device: Optional[str] = None,
    lr: float = 0.001
) -> Dict[str, Any]:
    """Run the training loop across all tasks.

    Args:
        model: The model to train
        tasks_data: List of task data tuples
        feature_assignments: List of feature indices per task
        n_epochs: Number of training epochs per task
        train_heads: Whether to train head weights
        n_tasks: Total number of tasks
        logger: Optional MetricsLogger for logging
        log_interval: How often to log metrics
        training_mode: 'sequential' (train on current task only) or 
                      'cumulative' (train on all tasks seen so far)
        lr: Learning rate for Adam optimizer

    Returns:
        results: Dictionary with training metrics and model snapshots
    """
    results: Dict[str, Any] = {
        'task': [],
        'train_loss': [],
        'test_loss': [],
        'phi': [],
        'model': [],
        'train_loss_steps': {0: []},
        'theoretical_bounds': {},
        'empirical_loss_change': {}
    }

    # Store initial state
    results['phi'].append(model.get_encoder_matrix().copy())
    results['model'].append(deepcopy(model))

    for task_idx, (F_train, F_test, y_train, y_test, _, _) in enumerate(tasks_data):
        print(f"\n=== Task {task_idx + 1} ===")

        # Create metric callbacks for this training phase
        metric_callbacks = create_metric_callbacks(
            model, tasks_data, feature_assignments, 
            features_active_per_task, task_idx, n_tasks
        )

        # Prepare training data based on training mode
        if training_mode == 'cumulative' and task_idx > 0:
            # Accumulate data from all tasks seen so far with task IDs
            F_train_combined = [tasks_data[t][0] for t in range(task_idx + 1)]
            y_train_combined = [tasks_data[t][2] for t in range(task_idx + 1)]
            
            # Create task ID arrays for each sample
            task_id_arrays = [
                np.full(tasks_data[t][0].shape[0], t, dtype=np.int64)
                for t in range(task_idx + 1)
            ]
            
            features = np.vstack(F_train_combined)
            targets = np.vstack([y.reshape(-1, 1) if y.ndim == 1 else y 
                                 for y in y_train_combined])
            task_ids = np.concatenate(task_id_arrays)
            
            # Flatten if single output
            if targets.shape[1] == 1:
                targets = targets.ravel()
            
            print(f"Cumulative training: {features.shape[0]} samples from tasks 1-{task_idx + 1}")
        else:
            # Sequential training: train on current task only
            features = F_train
            targets = y_train
            task_ids = task_idx  # Single task ID
        
        # Train model (unified function handles both single-task and multi-task)
        print(f"Training encoder and head(s)...")
        train_losses = train_model(
            model, features, targets, task_ids,
            n_epochs=n_epochs, lr=lr,
            train_encoder=True, train_heads=train_heads,
            logger=logger, metric_callbacks=metric_callbacks, log_interval=log_interval
        )

        if train_losses:
            print(f"Final training loss: {train_losses[-1]:.4f}")
        else:
            print("No training performed.")

        results['train_loss_steps'][0] += train_losses

        # Evaluate on current task's test set
        test_loss = evaluate_model(model, F_test, y_test, task_idx)
        print(f"Final test loss: {test_loss:.4f}")

        # Store results
        results['task'].append(task_idx + 1)
        results['train_loss'].append(train_losses[-1] if train_losses else 0.0)
        results['test_loss'].append(test_loss)
        results['phi'].append(model.get_encoder_matrix().copy())
        results['model'].append(deepcopy(model))

    return results


def _compute_bounds(
    results: Dict[str, Any],
    tasks_data: List[Tuple],
    n_tasks: int
) -> None:
    """Compute theoretical bounds and empirical loss changes."""
    models = results['model']
    phi_snapshots = results['phi']

    for task_A_idx in range(n_tasks):
        for snapshot_idx in range(task_A_idx + 1, len(models)):
            task_B_idx = snapshot_idx - 1
            key = f"task_{task_A_idx}_after_{task_B_idx}"

            phi = phi_snapshots[snapshot_idx]
            head_weights = [models[snapshot_idx].get_head_weights(i) for i in range(n_tasks)]

            exact, bound, components = compute_theoretical_bound(
                tasks_data, phi, head_weights, task_A_idx, task_B_idx
            )

            if key not in results['theoretical_bounds']:
                results['theoretical_bounds'][key] = {'exact': [], 'bound': [], 'components': []}

            results['theoretical_bounds'][key]['exact'].append(exact)
            results['theoretical_bounds'][key]['bound'].append(bound)
            results['theoretical_bounds'][key]['components'].append(components)

            # Compute empirical loss change
            F_test_A = tasks_data[task_A_idx][1]
            y_test_A = tasks_data[task_A_idx][3]

            loss_at_A = evaluate_model(models[task_A_idx + 1], F_test_A, y_test_A, task_A_idx)
            loss_after_B = evaluate_model(models[snapshot_idx], F_test_A, y_test_A, task_A_idx)

            if key not in results['empirical_loss_change']:
                results['empirical_loss_change'][key] = []
            results['empirical_loss_change'][key].append(float(loss_after_B) - float(loss_at_A))


def simulate_continual_learning(
    n_tasks: int = 5,
    n_features_per_task: int = 8,
    total_features: int = 20,
    m_dims: int = 40,
    n_samples: int = 5000,
    overlap_type: float = 1.0,
    importance_sharing: float = 0.0,
    n_epochs: int = 50,
    n_heads_per_task: int = 1,
    phi_depth: int = 5,
    phi_nonlinear: bool = True,
    study_layer: int = 1,
    train_heads: bool = True,
    alpha: Optional[float] = None,
    logger: Optional[MetricsLogger] = None,
    log_interval: int = 10,
    training_mode: str = 'sequential',
    device: Optional[str] = None,
    lr: float = 0.001
) -> Tuple[Dict[str, Any], List[List[int]], List[List[int]], List[Tuple], FeatureReaderModel]:
    """Simulate continual learning with gradient-based training.

    Args:
        n_tasks: Number of sequential tasks
        n_features_per_task: Features assigned to each task
        total_features: Total number of input features
        m_dims: Embedding dimension
        n_samples: Samples per task
        overlap_type: Float 0.0-1.0 (0=none/disjoint, 1=full/shared features)
        importance_sharing: Float 0.0-1.0 (0=different/task-specific, 1=shared)
        n_epochs: Training epochs per task
        n_heads_per_task: Output heads per task
        phi_depth: Encoder depth
        phi_nonlinear: Use ReLU activations in encoder
        study_layer: Layer to analyze
        train_heads: Whether to train task heads
        alpha: If set, controls angle between consecutive heads
        logger: Optional MetricsLogger for per-epoch logging
        log_interval: How often to log metrics (every N epochs)
        training_mode: 'sequential' or 'cumulative'
        device: Device to run training on ('cuda' or 'cpu')
        lr: Learning rate for Adam optimizer

    Returns:
        results: Dictionary with training metrics and snapshots
        feature_assignments: List of feature indices per task
        tasks_data: List of task data tuples
        model: Final trained model
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize model
    model = FeatureReaderModel(
        total_features, m_dims, n_tasks, n_heads_per_task,
        phi_depth, phi_nonlinear, study_layer=study_layer
    ).to(device)

    # Initialize heads with controlled angles if alpha is set
    if alpha is not None:
        initialize_model_heads(model, alpha, n_tasks, n_heads_per_task, m_dims)

    # Generate task data
    tasks_data, feature_assignments, features_active_per_task = _generate_all_task_data(
        n_tasks, n_features_per_task, total_features,
        n_samples, overlap_type, importance_sharing, n_heads_per_task
    )

    # Run training simulation
    results = _run_training_loop(
        model, tasks_data, feature_assignments, features_active_per_task, 
        n_epochs, train_heads, n_tasks,
        logger=logger, log_interval=log_interval, training_mode=training_mode,
        device=device, lr=lr
    )

    # Compute theoretical bounds
    _compute_bounds(results, tasks_data, n_tasks)
    
    # Compute CKA, Arrangement Distortion, and Effective Rank evolution
    cka_within, cka_cross = compute_cka_evolution(results['model'], tasks_data)
    results['cka_within_task'] = cka_within
    results['cka_cross_task'] = cka_cross
    results['arrangement_distortion'] = compute_arrangement_distortion_evolution(results['phi'], features_active_per_task)
    results['effective_rank'] = compute_effective_rank_evolution(results['model'], tasks_data)

    return results, feature_assignments, features_active_per_task, tasks_data, model


def _run_joint_training(
    model: FeatureReaderModel,
    tasks_data: List[Tuple],
    feature_assignments: List[List[int]],
    features_active_per_task: List[List[int]],
    n_epochs: int,
    train_heads: bool,
    device: str,
    save_dir: Optional[str] = None,
    log_interval: int = 10,
    lr: float = 0.001
) -> Dict[str, Any]:
    """Train a fresh model on all tasks simultaneously as an upper bound.

    Args:
        model: The model to train (already initialized)
        tasks_data: List of task data tuples
        feature_assignments: List of feature indices per task
        n_epochs: Training epochs
        train_heads: Whether to train heads
        device: Device to run on
        save_dir: Optional directory for saving metrics
        log_interval: Logging interval
        lr: Learning rate

    Returns:
        results: Dictionary with joint training results
    """
    model = model.to(device)
    n_tasks = len(tasks_data)
    n_heads_per_task = model.n_heads_per_task

    # Combine all training data
    F_train_combined = [t[0] for t in tasks_data]
    y_train_combined = [t[2] for t in tasks_data]
    task_ids_combined = [np.full(t[0].shape[0], i, dtype=np.int64) for i, t in enumerate(tasks_data)]

    features = np.vstack(F_train_combined)
    targets = np.vstack([y.reshape(-1, n_heads_per_task) if y.ndim == 1 else y 
                         for y in y_train_combined])
    if targets.shape[1] == 1:
        targets = targets.ravel()
    task_ids = np.concatenate(task_ids_combined)

    print(f"\n--- Joint Training (Upper Bound) ---")
    print(f"Total samples: {features.shape[0]} from all {n_tasks} tasks")
    
    # Create metric callbacks for joint training (monitoring all tasks)
    metric_callbacks = create_metric_callbacks(
        model, tasks_data, feature_assignments, 
        features_active_per_task, n_tasks - 1, n_tasks
    )
    
    # Create a separate logger for joint training if save_dir is provided
    joint_logger = MetricsLogger(save_dir, filename="joint_training_metrics.csv") if save_dir else None
    
    train_model(
        model, features, targets, task_ids,
        n_epochs=n_epochs, lr=lr,
        train_encoder=True, train_heads=train_heads,
        logger=joint_logger, metric_callbacks=metric_callbacks, log_interval=log_interval
    )
    
    if joint_logger:
        joint_logger.save()

    # Evaluate on all tasks
    results = {
        'test_loss': [], 
        'accuracy': [],
        'mse': [],
        'capacity': [],
        'capacity_norm': [],
        'norm': [],
        'gamma': [],
        'effective_rank': []
    }
    
    phi_final = model.get_encoder_matrix()
    
    for i in range(n_tasks):
        _, F_test, _, y_test, _, _ = tasks_data[i]
        feat_idxs = feature_assignments[i]
        
        # Loss and Accuracy
        loss = evaluate_model(model, F_test, y_test, i)
        results['test_loss'].append(float(loss))
        results['mse'].append(float(loss))
        results['accuracy'].append(1.0 / (1.0 + float(loss)))
        
        # Structural metrics
        results['capacity'].append(compute_task_capacity(phi_final, feat_idxs))
        results['capacity_norm'].append(compute_task_capacity_norm(phi_final, feat_idxs))
        results['norm'].append(compute_task_norm(phi_final, feat_idxs))
        results['gamma'].append(compute_task_gamma(phi_final, model.get_head_weights(i), feat_idxs))
        
        # Effective rank
        with torch.no_grad():
            f_torch = torch.as_tensor(F_test, dtype=torch.float32).to(device)
            activations = model.encoder(f_torch).cpu().numpy()
            results['effective_rank'].append(compute_effective_rank(activations))
    
    print(f"Joint training final test losses: {results['test_loss']}")
    return results


def run_experiments(
    m_dims: int = 10,
    n_tasks: int = 10,
    total_features: int = 100,
    n_epochs: int = 50,
    n_samples: int = 5000,
    overlap_type: float = 1.0,
    importance_sharing: float = 0.0,
    n_heads: int = 1,
    phi_depth: int = 5,
    phi_nonlinear: bool = True,
    study_layer: int = -1,
    train_heads: bool = True,
    alpha: Optional[float] = None,
    save_dir: Optional[str] = None,
    log_interval: int = 10,
    training_mode: str = 'sequential',
    device: Optional[str] = None,
    run_joint: bool = False,
    lr: float = 0.001
) -> Dict[str, Any]:
    """Run experiments with specified configuration.

    Args:
        m_dims: Embedding dimension
        n_tasks: Number of tasks
        total_features: Total input features
        n_epochs: Training epochs per task
        n_samples: Samples per task
        overlap_type: Float 0.0-1.0 (0=none, 1=full)
        importance_sharing: Float 0.0-1.0 (0=different, 1=shared)
        n_heads: Heads per task
        phi_depth: Encoder depth
        phi_nonlinear: Use ReLU in encoder
        study_layer: Layer to analyze
        train_heads: Whether to train heads
        alpha: Angle control for head initialization
        save_dir: Directory for saving metrics CSV (if provided)
        log_interval: How often to log metrics during training
        training_mode: 'sequential' or 'cumulative'
        device: Device to run training on ('cuda' or 'cpu')
        run_joint: Whether to run joint training upper bound
        lr: Learning rate

    Returns:
        results: Complete experiment results with metrics
    """
    n_features_per_task = total_features // n_tasks
    
    # Create logger if save_dir is provided (training metrics go to training_metrics.csv)
    logger = MetricsLogger(save_dir, filename="training_metrics.csv") if save_dir else None

    print(f"\n{'=' * 50}")
    print(f"Configuration: {overlap_type} overlap, {importance_sharing} importance, {training_mode} training")
    print(f"{'=' * 50}")

    results, feature_assignments, features_active_per_task, tasks_data, model = simulate_continual_learning(
        n_tasks=n_tasks,
        n_features_per_task=n_features_per_task,
        total_features=total_features,
        m_dims=m_dims,
        overlap_type=overlap_type,
        importance_sharing=importance_sharing,
        n_epochs=n_epochs,
        n_samples=n_samples,
        n_heads_per_task=n_heads,
        phi_depth=phi_depth,
        phi_nonlinear=phi_nonlinear,
        study_layer=study_layer,
        train_heads=train_heads,
        alpha=alpha,
        logger=logger,
        log_interval=log_interval,
        training_mode=training_mode,
        device=device,
        lr=lr
    )

    # Compute evolution metrics (for backward compatibility with plotting)
    phi_snapshots = results['phi']
    models = results['model']

    results['capacity'] = compute_capacities_evolution_filtered(
        phi_snapshots, feature_assignments, features_active_per_task)
    results['capacity_inter'] = compute_capacities_inter_evolution_filtered(
        phi_snapshots, feature_assignments, features_active_per_task)
    results['capacity_norm'] = compute_capacity_norms_evolution_filtered(
        phi_snapshots, feature_assignments, features_active_per_task)
    results['capacity_norm_inter'] = compute_capacity_norms_inter_evolution_filtered(
        phi_snapshots, feature_assignments, features_active_per_task)
    
    tasks_sigma = [t[0].T @ t[0] / max(1, t[0].shape[0]) for t in tasks_data]
    results['capacity_readout'] = compute_capacities_readout_evolution_filtered(
        phi_snapshots, feature_assignments, tasks_sigma)

    results['norm'] = compute_norms_evolution_filtered(
        phi_snapshots, feature_assignments)

    head_weights = [model.get_head_weights(i) for i in range(n_tasks)]
    results['gamma'] = compute_gamma_evolution_filtered(
        phi_snapshots, head_weights, features_active_per_task)

    results['accuracy'] = compute_accuracy_evolution(models, tasks_data)
    results['accuracy_probe'] = compute_accuracy_evolution(
        models, tasks_data, intervention='probe')
    # results['accuracy_minim'] = compute_accuracy_evolution(
    #     models, tasks_data, intervention='minimizer')
    results['accuracy_leastgamma'] = compute_accuracy_evolution(
        models, tasks_data, intervention='least_gamma')

    results['mse'] = compute_mse_evolution(models, tasks_data)
    results['mse_probe'] = compute_mse_evolution(
        models, tasks_data, intervention='probe')
    results['mse_leastgamma'] = compute_mse_evolution(
        models, tasks_data, intervention='least_gamma')

    # Run joint training if requested
    if run_joint:
        # Start from the exact same initial model state as the sequential run
        initial_model = deepcopy(results['model'][0])
        joint_results = _run_joint_training(
            model=initial_model,
            tasks_data=tasks_data,
            feature_assignments=feature_assignments,
            features_active_per_task=features_active_per_task,
            n_epochs=n_epochs,
            train_heads=train_heads,
            device=device if device else ("cuda" if torch.cuda.is_available() else "cpu"),
            save_dir=save_dir,
            log_interval=log_interval,
            lr=lr
        )
        results['joint'] = joint_results

    # Save metrics if logger was created
    if logger is not None:
        logger.save()

    print(f"\nSummary: Final test loss: {results['test_loss'][-1]:.4f}")

    return results
