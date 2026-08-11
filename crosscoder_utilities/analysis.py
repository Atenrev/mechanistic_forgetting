"""
Analysis runner for crosscoder metrics evolution.

Orchestrates loading SAE checkpoints, computing metric evolutions across tasks,
aggregating results across seeds, and generating plots/CSV outputs.
"""

import csv
import json
import logging
import os
from collections import defaultdict
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import torch

from .sae import create_sae
from .metrics import (
    compute_capacities_evolution,
    compute_capacities_norm_evolution,
    compute_norms_evolution,
    compute_cossim_evolution,
    compute_gammas_evolution,
    compute_betas_evolution,
    compute_capacity_gamma_evolution,
    compute_activation_variance_evolution,
    select_top_features,
)
from .utils import plot_task_metrics, extract_classifier_weight


logger = logging.getLogger(__name__)


def _load_sae_from_checkpoint(checkpoint_path: str, device: str) -> Tuple[torch.nn.Module, Dict]:
    """Load SAE model and config from checkpoint."""
    from overcomplete.sae import TopKSAE, BatchTopKSAE, JumpSAE
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    sae_config = checkpoint['sae_config']
    
    architecture = sae_config['architecture']
    input_dim = sae_config['input_dim']
    nb_concepts = sae_config['nb_concepts']
    sparse_factor = sae_config['sparse_factor']
    
    if architecture == 'BatchTopKSAE':
        sae = BatchTopKSAE(
            input_shape=input_dim,
            nb_concepts=nb_concepts,
            top_k=sparse_factor,
            device=device,
        )
    elif architecture == 'TopKSAE':
        sae = TopKSAE(
            input_shape=input_dim,
            nb_concepts=nb_concepts,
            top_k=sparse_factor,
            device=device,
        )
    elif architecture == 'JumpSAE':
        sae = JumpSAE(
            input_shape=input_dim,
            nb_concepts=nb_concepts,
            device=device,
        )
    else:
        raise ValueError(f"Unknown SAE architecture: {architecture}")
    
    sae.load_state_dict(checkpoint['model_state_dict'])
    
    if architecture == 'BatchTopKSAE' and 'running_threshold' in sae_config:
        sae.running_threshold = sae_config['running_threshold']
    
    sae.eval()
    return sae, sae_config


def _load_classifier_weights(
    checkpoints_dir: str,
    num_tasks: int,
    device: str,
) -> Dict[int, torch.Tensor]:
    """Load classifier weights from model checkpoints for all tasks."""
    classifier_weights = {}
    
    for task_id in range(num_tasks):
        checkpoint_path = os.path.join(checkpoints_dir, f"checkpoint_{task_id + 1}.pt")
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model_state = checkpoint.get('model_state_dict', {})
        
        weight = extract_classifier_weight(model_state, task_id, device)
        if weight is not None:
            classifier_weights[task_id] = weight
    
    return classifier_weights


def _aggregate_mean_std(
    data: List[Dict[str, Dict[Any, List[float]]]]
) -> Tuple[Dict[str, Dict[Any, List[float]]], Dict[str, Dict[Any, List[float]]]]:
    """
    Aggregate per-seed results into mean and std (over seeds).
    
    Args:
        data: List of per-seed metric dictionaries
        
    Returns:
        Tuple of (mean_dict, std_dict)
    """
    if not data:
        return {}, {}

    groups = set()
    for d in data:
        groups.update(d.keys())

    mean: Dict[str, Dict[Any, List[float]]] = {g: {} for g in groups}
    std: Dict[str, Dict[Any, List[float]]] = {g: {} for g in groups}

    for group in groups:
        all_keys = set()
        for d in data:
            if group in d:
                all_keys.update(d[group].keys())
        
        for key in all_keys:
            arrays: List[np.ndarray] = []
            max_len = 0
            
            for d in data:
                if group in d and key in d[group]:
                    arr = np.asarray(d[group][key], dtype=float)
                    arrays.append(arr)
                    max_len = max(max_len, arr.shape[0])
            
            # Pad to same length with NaN
            padded = []
            for arr in arrays:
                if arr.shape[0] < max_len:
                    pad = np.full((max_len - arr.shape[0],), np.nan)
                    arr = np.concatenate([arr, pad], axis=0)
                padded.append(arr)
            
            stacked = np.stack(padded, axis=0)
            mean[group][key] = np.nanmean(stacked, axis=0).tolist()
            std[group][key] = np.nanstd(stacked, axis=0).tolist()

    return mean, std


def _save_metrics_csv(
    mean: Dict[str, Dict[Any, List[float]]],
    std: Dict[str, Dict[Any, List[float]]],
    output_path: str,
) -> None:
    """Save aggregated metrics to CSV file."""
    rows: List[List[Any]] = []
    
    for metric_name, per_task in mean.items():
        for task_key, values in per_task.items():
            try:
                task_idx_disp = int(task_key) + 1
            except (ValueError, TypeError):
                task_idx_disp = task_key
            
            for stage_idx, value in enumerate(values):
                std_val = 0.0
                try:
                    if metric_name in std and task_key in std[metric_name]:
                        if stage_idx < len(std[metric_name][task_key]):
                            std_val = float(std[metric_name][task_key][stage_idx])
                except (KeyError, IndexError, TypeError):
                    std_val = 0.0
                
                rows.append([metric_name, task_idx_disp, stage_idx + 1, float(value), std_val])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric_name', 'training_exp', 'eval_exp', 'mean_value', 'std_value'])
        writer.writerows(rows)
    
    logger.info(f"Saved metrics CSV: {output_path}")


def _load_cached_results(csv_path: str) -> Tuple[Dict, Dict]:
    """Load previously computed results from CSV cache."""
    import pandas as pd
    
    df = pd.read_csv(csv_path)
    mean: Dict[str, Dict[Any, List[float]]] = {}
    std: Dict[str, Dict[Any, List[float]]] = {}
    
    for metric in df['metric_name'].unique():
        metric_df = df[df['metric_name'] == metric]
        mean[metric] = {}
        std[metric] = {}
        
        for task in metric_df['training_exp'].unique():
            task_df = metric_df[metric_df['training_exp'] == task]
            task_key = int(task) - 1 if str(task).isdigit() else task
            mean[metric][task_key] = task_df['mean_value'].tolist()
            std[metric][task_key] = task_df['std_value'].tolist()
    
    return mean, std


def generate_plots(
    mean: Dict,
    std: Dict,
    output_path: str,
    fig_size: Tuple[float, float],
    fig_format: str,
) -> None:
    """Generate plots for all metrics."""
    import matplotlib.pyplot as plt
    
    params = {
        'text.usetex': True,
        'font.size': 8,
    }
    plt.rcParams.update(params)
    
    metric_names = [
        'capacities', 'capacities_norm', 'gammas', 'betas',
        'capacity_gamma', 'activation_var', 'norms',
    ]
    
    for metric in metric_names:
        if metric not in mean:
            continue
        
        try:
            plot_task_metrics(
                mean[metric],
                std=std.get(metric, {}),
                title="",
                xlabel="Task",
                ylabel=metric,
                metric=metric,
                save_dir=output_path,
                figsize=fig_size,
                output_format=fig_format,
                show_legend=False,
            )
        except Exception as e:
            logger.warning(f"Failed to plot {metric}: {e}")


class AnalysisRunner:
    """
    Runs crosscoder metrics analysis across seeds.
    
    Computes evolution metrics (capacities, gammas, norms, etc.) for each seed,
    aggregates results, generates plots, and saves CSV outputs.
    """
    
    def __init__(
        self,
        experiment_name: str,
        checkpoints_dir: str,
        task_sequence: int,
        seeds: List[int],
        architecture: str = "TopKSAE",
        sparse_factor: int = 6,
        layer_hidden_states: int = -1,
        top_k_features: int = 5,
        filter_unique: bool = False,
        output_dir: str = "results/crosscoder",
        device: str = "cuda",
    ):
        """
        Initialize the analysis runner.
        
        Args:
            experiment_name: Name of the experiment (e.g., "CIFAR10_5tasks")
            checkpoints_dir: Base directory for checkpoints
            task_sequence: Task sequence ID
            seeds: List of seed IDs to analyze
            architecture: SAE architecture name
            sparse_factor: SAE sparsity factor
            layer_hidden_states: Layer for hidden states extraction
            top_k_features: Number of top features per task
            filter_unique: Keep only task-unique features
            output_dir: Base output directory for results
            device: Computation device
        """
        self.experiment_name = experiment_name
        self.checkpoints_dir = checkpoints_dir
        self.task_sequence = task_sequence
        self.seeds = seeds
        self.architecture = architecture
        self.sparse_factor = sparse_factor
        self.layer_hidden_states = layer_hidden_states
        self.top_k_features = top_k_features
        self.filter_unique = filter_unique
        self.output_dir = output_dir
        self.device = device
    
    @property
    def output_name(self) -> str:
        """Generate output directory name based on configuration."""
        seeds_str = '-'.join(str(s) for s in self.seeds)
        return (
            f"exp={self.experiment_name}_arch={self.architecture}_s={self.sparse_factor}"
            f"_seq={self.task_sequence}_topk={self.top_k_features}"
            f"_filterUnique={self.filter_unique}_seeds={seeds_str}"
        )
    
    @property
    def output_path(self) -> str:
        """Full output directory path."""
        return os.path.join(self.output_dir, self.output_name)
    
    @property
    def csv_path(self) -> str:
        """Path to the metrics CSV file."""
        return os.path.join(self.output_path, "metrics_all.csv")
    
    def _get_checkpoint_dir(self, seed_id: int) -> str:
        """Get checkpoint directory for a specific seed."""
        return os.path.join(
            self.checkpoints_dir,
            f"seq_{self.task_sequence}",
            self.experiment_name,
            str(seed_id)
        )
    
    def _get_sae_checkpoint_path(self, seed_id: int) -> str:
        """Get SAE checkpoint path for a specific seed."""
        ckpt_dir = self._get_checkpoint_dir(seed_id)
        base_tag = f"{self.architecture}_{self.sparse_factor}_{self.layer_hidden_states}"
        return os.path.join(ckpt_dir, f"{base_tag}.pt")
    
    def _get_json_path(self, seed_id: int, suffix: str) -> str:
        """Get path to a statistics JSON file."""
        ckpt_dir = self._get_checkpoint_dir(seed_id)
        base_tag = f"{self.architecture}_{self.sparse_factor}_{self.layer_hidden_states}"
        return os.path.join(ckpt_dir, f"{base_tag}_{suffix}.json")
    
    def run(
        self,
        save_csv: bool = True,
        save_plots: bool = True,
        fig_size: Tuple[float, float] = (1.3, 1.1),
        fig_format: str = "pdf",
        use_cache: bool = True,
    ) -> Tuple[Dict, Dict, str]:
        """
        Run the analysis.
        
        Args:
            save_csv: Whether to save metrics CSV
            save_plots: Whether to generate plots
            fig_size: Figure size for plots
            fig_format: Figure format (png, pdf, etc.)
            use_cache: If True, load from cache if available
            
        Returns:
            Tuple of (mean_dict, std_dict, output_directory)
        """
        os.makedirs(self.output_path, exist_ok=True)
        
        # Check for cached results
        if use_cache and os.path.exists(self.csv_path):
            logger.info(f"Loading cached results from {self.csv_path}")
            mean, std = _load_cached_results(self.csv_path)
            
            if save_plots:
                generate_plots(mean, std, self.output_path, fig_size, fig_format)
            
            return mean, std, self.output_path
        
        # Collect per-seed results
        per_seed_data: List[Dict[str, Dict[Any, List[float]]]] = []
        
        for seed_id in self.seeds:
            logger.info(f"Processing seed {seed_id}...")
            
            try:
                seed_results = self._process_seed(seed_id)
                per_seed_data.append(seed_results)
            except Exception as e:
                logger.warning(f"Failed to process seed {seed_id}: {e}")
                continue
        
        if not per_seed_data:
            logger.error("No seeds were successfully processed.")
            return {}, {}, self.output_path
        
        # Aggregate across seeds
        mean, std = _aggregate_mean_std(per_seed_data)
        
        # Save outputs
        if save_csv:
            _save_metrics_csv(mean, std, self.csv_path)
        
        if save_plots:
            generate_plots(mean, std, self.output_path, fig_size, fig_format)
        
        logger.info(f"Analysis complete. Results saved to: {self.output_path}")
        return mean, std, self.output_path
    
    def _process_seed(self, seed_id: int) -> Dict[str, Dict[Any, List[float]]]:
        """Process a single seed and return its metrics."""
        # Load SAE
        sae_path = self._get_sae_checkpoint_path(seed_id)
        if not os.path.exists(sae_path):
            raise FileNotFoundError(f"SAE checkpoint not found: {sae_path}")
        
        sae, sae_config = _load_sae_from_checkpoint(sae_path, self.device)
        
        # Determine number of tasks from SAE config
        input_dim_total = sae_config['input_dim']
        # We need to infer num_tasks - check if there's a way from the checkpoint
        # For now, assume we can get it from the checkpoints directory structure
        ckpt_dir = self._get_checkpoint_dir(seed_id)
        num_tasks = self._infer_num_tasks(ckpt_dir)
        input_dim = input_dim_total // num_tasks
        
        # Load JSON statistics
        importance_json = self._load_json(seed_id, "importance")
        betas_json = self._load_json(seed_id, "betas")
        variances_json = self._load_json(seed_id, "variances")
        
        # Load classifier weights
        classifier_weights = _load_classifier_weights(ckpt_dir, num_tasks, self.device)
        
        # Select top features
        features_per_task = select_top_features(
            importance_json,
            num_tasks,
            top_k=self.top_k_features,
            filter_unique=self.filter_unique,
        )
        
        # Compute metrics evolutions
        capacities_evolution = compute_capacities_evolution(
            sae, num_tasks, input_dim, features_per_task
        )
        capacities_norm_evolution = compute_capacities_norm_evolution(
            sae, num_tasks, input_dim, features_per_task
        )
        norms_evolution = compute_norms_evolution(
            sae, num_tasks, input_dim, features_per_task
        )
        cossim_evolution = compute_cossim_evolution(
            sae, num_tasks, input_dim, features_per_task
        )
        gammas_evolution = compute_gammas_evolution(
            sae, classifier_weights, num_tasks, input_dim, features_per_task, self.device
        )
        betas_evolution = compute_betas_evolution(
            betas_json, num_tasks, features_per_task
        )
        capacity_gamma_evolution = compute_capacity_gamma_evolution(
            capacities_evolution, gammas_evolution, self.device
        )
        activation_var_evolution = compute_activation_variance_evolution(
            variances_json, num_tasks, features_per_task
        )
        
        return {
            "capacities": capacities_evolution,
            "capacities_norm": capacities_norm_evolution,
            "gammas": gammas_evolution,
            "betas": betas_evolution,
            "capacity_gamma": capacity_gamma_evolution,
            "norms": norms_evolution,
            "cossim": cossim_evolution,
            "activation_var": activation_var_evolution,
        }
    
    def _infer_num_tasks(self, ckpt_dir: str) -> int:
        """Infer number of tasks from checkpoint files."""
        num_tasks = 0
        for filename in os.listdir(ckpt_dir):
            if filename.startswith("checkpoint_") and filename.endswith(".pt"):
                try:
                    task_num = int(filename.replace("checkpoint_", "").replace(".pt", ""))
                    num_tasks = max(num_tasks, task_num)
                except ValueError:
                    continue
        return num_tasks
    
    def _load_json(self, seed_id: int, suffix: str) -> Dict:
        """Load a JSON statistics file."""
        path = self._get_json_path(seed_id, suffix)
        if not os.path.exists(path):
            logger.warning(f"JSON file not found: {path}")
            return {}
        
        with open(path, "r") as f:
            return json.load(f)
