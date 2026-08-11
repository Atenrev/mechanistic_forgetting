"""
Statistics computation for crosscoder analysis.

Computes importance scores, betas, and variances for mechanistic analysis.
"""

from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from einops import einsum

from .utils import extract_classifier_weight


def compute_one_hot_labels(task_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Convert task labels to one-hot encoding with {-1, 1} values.
    
    Args:
        task_labels: Tensor of class labels
        
    Returns:
        One-hot tensor with 1 for correct class, -1 for others
    """
    if num_classes >= task_labels.max().item() + 1:
        one_hot = F.one_hot(task_labels, num_classes=num_classes).float()
        one_hot = one_hot * 2 - 1  # Convert {0,1} to {-1,1}
    else:
        classes_in_task = torch.unique(task_labels)
    
        # Build lookup table: original class IDs -> {0, 1, ...}
        lookup = torch.full(
            (int(task_labels.max()) + 1,), -1,
            dtype=torch.long, device=task_labels.device
        )
        lookup[classes_in_task] = torch.arange(len(classes_in_task), device=task_labels.device)
        
        # Remap labels and create one-hot
        mapped = lookup[task_labels]
        assert (mapped >= 0).all(), "Labels outside of classes_in_task"
        
        one_hot = F.one_hot(mapped, num_classes=num_classes)
        
        # Replace 0s with -1s
        one_hot = one_hot.masked_fill(one_hot == 0, -1)
    
    return one_hot


def compute_betas(
    codes: torch.Tensor,
    task_labels: torch.Tensor,
    num_classes: int,
    sample_indices: List[int],
) -> torch.Tensor:
    """
    Compute betas (Eq. 6): E_x[y(x) * f_i(x)] for each feature.
    
    Args:
        codes: SAE codes [n_samples, width, height, n_concepts]
        task_labels: Labels for filtered samples
        sample_indices: Indices of samples belonging to this task
        
    Returns:
        Betas tensor [n_concepts, n_classes]
    """
    one_hot = compute_one_hot_labels(task_labels, num_classes)
    
    # Flatten spatial dimensions
    codes_flat = codes.view(codes.shape[0], -1, codes.shape[-1])
    codes_filtered = codes_flat[sample_indices]
    
    # Compute betas via einsum
    betas = einsum(
        codes_filtered, one_hot.to(codes_filtered.dtype),
        "n_samples n_patches n_concepts, n_samples n_classes -> n_concepts n_classes n_samples n_patches"
    )
    
    # Average over samples and patches
    return betas.mean(dim=(-1, -2))


class StatisticsComputer:
    """
    Computes importance, betas, and variances for mechanistic analysis.
    """
    
    def __init__(
        self,
        checkpoints: Dict[int, Dict[str, Any]],
        labels_per_task: List[List[int]],
        device: str = "cuda",
    ):
        """
        Initialize the statistics computer.
        
        Args:
            checkpoints: Model checkpoints dictionary
            labels_per_task: List of class labels for each task
            device: Device for computation
        """
        self.checkpoints = checkpoints
        self.labels_per_task = labels_per_task
        self.device = device
    
    def _compute_variances(
        self,
        codes: torch.Tensor,
        sample_indices: List[int],
    ) -> List:
        """Compute per-feature activation covariance."""
        codes_flat = codes.view(codes.shape[0], -1, codes.shape[-1])
        codes_filtered = codes_flat[sample_indices]
        
        # Average over patches
        f_per_image = codes_filtered.mean(dim=1)
        
        # Compute Sigma = E[f f^T]
        N = max(f_per_image.shape[0], 1)
        Sigma = (f_per_image.t() @ f_per_image) / N
        
        return Sigma.detach().cpu().tolist()
    
    def _compute_task_statistics(
        self,
        task_i: int,
        labels: np.ndarray,
        codes: torch.Tensor,
        dict_weights: torch.Tensor,
        input_dim: int,
    ) -> Optional[Dict[str, List]]:
        """
        Compute statistics for a single task.
        
        Args:
            task_i: Task index
            labels: All test labels
            codes: SAE codes
            dict_weights: SAE dictionary weights [n_concepts, num_tasks, d_model]
            input_dim: Per-task hidden dimension
            
        Returns:
            Dictionary with importance, betas, variances (or None if failed)
        """
        # Get classes for this task
        classes_in_task = self.labels_per_task[task_i] if self.labels_per_task else [task_i * 2, task_i * 2 + 1]
        
        # Get classifier weights from checkpoint
        exp_id = task_i + 1
        checkpoint = self.checkpoints.get(exp_id, {})
        classifier_weights = extract_classifier_weight(
            checkpoint.get("model_state_dict", {}), task_i, self.device
        )
        num_classes = classifier_weights.shape[0] if classifier_weights is not None else 0
        task_incremental = classifier_weights is not None and classifier_weights.shape[0] == len(classes_in_task)
        
        if classifier_weights is None:
            return None
        
        # Filter samples for this task
        sample_indices = [i for i, label in enumerate(labels) if label in classes_in_task]
        task_labels = torch.tensor(labels)[sample_indices]
        
        # Compute betas
        betas = compute_betas(codes, task_labels, num_classes, sample_indices)
        
        # Compute gamma: decoder weights @ classifier weights
        dict_weights_task = dict_weights[:, task_i, :].detach()
        gamma = einsum(
            dict_weights_task.to(self.device), classifier_weights,
            "n_concepts d, n_classifiers d -> n_concepts n_classifiers"
        )
        
        # Handle single vs multiple classifiers
        n_classifiers = gamma.shape[-1]
        if n_classifiers == 1:
            gamma = gamma.squeeze(-1)
            
        if not task_incremental:
            betas = betas[:, classes_in_task]
            gamma = gamma[:, classes_in_task]
        
        # Compute importance
        importance = betas.to(self.device) * gamma
        if n_classifiers > 1:                
            importance = importance.mean(dim=-1)
        
        # Compute variances (covariance matrix of activations)
        variances = self._compute_variances(codes, sample_indices)
        
        return {
            'importance': importance.detach().cpu().tolist(),
            'betas': betas.detach().cpu().tolist(),
            'variances': variances,
        }
    
    def compute_all(
        self,
        sae: torch.nn.Module,
        codes: torch.Tensor,
        test_loader: DataLoader,
        input_dim: int,
        num_tasks: int,
    ) -> Tuple[Dict, Dict, Dict]:
        """
        Compute importance, betas, and variances for all tasks.
        
        Args:
            sae: Trained SAE model
            codes: SAE codes [n_samples, w, h, n_concepts]
            test_loader: DataLoader for test set
            input_dim: Per-task input dimension
            num_tasks: Number of tasks
            
        Returns:
            Tuple of (importance_dict, betas_dict, variances_dict)
        """
        # Get all test labels
        labels = []
        for _, y in test_loader:
            labels.extend(y.tolist())
        labels = np.array(labels)
        
        # Get SAE dictionary weights
        dict_weights = sae.dictionary._weights.view(-1, num_tasks, input_dim)
        
        importance_dict = {}
        betas_dict = {}
        variances_dict = {}
        
        for task_i in range(num_tasks):
            result = self._compute_task_statistics(
                task_i=task_i,
                labels=labels,
                codes=codes,
                dict_weights=dict_weights,
                input_dim=input_dim,
            )
            
            if result is not None:
                importance_dict[task_i] = result['importance']
                betas_dict[task_i] = result['betas']
                variances_dict[task_i] = result['variances']
        
        return importance_dict, betas_dict, variances_dict
