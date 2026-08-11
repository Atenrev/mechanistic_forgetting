"""
Metrics computation for crosscoder analysis.

Computes evolution metrics across tasks: capacities, gammas, norms, etc.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import einsum


def compute_capacity(h: torch.Tensor, full_decoder_weights: torch.Tensor) -> float:
    """
    Compute capacity for a set of decoder weight vectors.
    
    Args:
        h: Decoder weights [d_model, n_concepts]
        full_decoder_weights: Full decoder weight matrix [d_model, n_concepts]
        
    Returns:
        Mean capacity across concepts
    """
    capacities = []
    for h_i in h.T:
        numerator = (h_i @ h_i) ** 2
        denominator = torch.sum((h_i @ full_decoder_weights) ** 2) + 1e-5
        capacities.append((numerator / denominator).cpu().detach().numpy())
    return np.mean(capacities).item()


def compute_capacity_norm(h: torch.Tensor, full_decoder_weights: torch.Tensor) -> float:
    """
    Compute capacity using 1/sum(cossim(h_i, w_j)^2).
    
    Args:
        h: Decoder weights [d_model, n_concepts]
        full_decoder_weights: Full decoder weight matrix [d_model, n_concepts]
        
    Returns:
        Mean capacity (normalized) across concepts
    """
    capacities = []
    for h_i in h.T:
        cos_sims = F.cosine_similarity(
            h_i.unsqueeze(0), 
            full_decoder_weights.transpose(0, 1), 
            dim=-1
        )
        numerator = 1.0
        denominator = torch.sum(cos_sims ** 2) + 1e-5
        capacities.append((numerator / denominator).cpu().detach().numpy())
    return np.mean(capacities).item()


def compute_capacities_evolution(
    sae: torch.nn.Module,
    num_tasks: int,
    input_dim: int,
    features_per_task: Dict[int, torch.Tensor],
) -> Dict[int, List[float]]:
    """
    Compute capacity evolution for top features of each task across all tasks.
    
    Args:
        sae: Trained SAE model
        num_tasks: Number of tasks
        input_dim: Per-task hidden dimension
        features_per_task: Top feature indices per task
        
    Returns:
        Dict mapping task -> list of capacities across evaluation stages
    """
    capacities_evolution = defaultdict(list)
    split_decoder_weights = sae.dictionary._weights.view(-1, num_tasks, input_dim)
    
    for i in range(num_tasks):
        for j in range(num_tasks):
            decoder_weights_j_of_top_i = split_decoder_weights[features_per_task[i], j].transpose(0, 1)
            full_decoder_weights = split_decoder_weights[:, j].transpose(0, 1)
            capacities_evolution[i].append(
                compute_capacity(decoder_weights_j_of_top_i, full_decoder_weights)
            )
    
    return dict(capacities_evolution)


def compute_capacities_norm_evolution(
    sae: torch.nn.Module,
    num_tasks: int,
    input_dim: int,
    features_per_task: Dict[int, torch.Tensor],
) -> Dict[int, List[float]]:
    """
    Compute normalized capacity evolution for top features of each task.
    """
    capacities_evolution = defaultdict(list)
    split_decoder_weights = sae.dictionary._weights.view(-1, num_tasks, input_dim)
    
    for i in range(num_tasks):
        for j in range(num_tasks):
            decoder_weights_j_of_top_i = split_decoder_weights[features_per_task[i], j].transpose(0, 1)
            full_decoder_weights = split_decoder_weights[:, j].transpose(0, 1)
            capacities_evolution[i].append(
                compute_capacity_norm(decoder_weights_j_of_top_i, full_decoder_weights)
            )
    
    return dict(capacities_evolution)


def compute_norms_evolution(
    sae: torch.nn.Module,
    num_tasks: int,
    input_dim: int,
    features_per_task: Dict[int, torch.Tensor],
) -> Dict[int, List[float]]:
    """
    Compute decoder weight norm evolution for top features of each task.
    """
    norms_evolution = defaultdict(list)
    split_decoder_weights = sae.dictionary._weights.view(-1, num_tasks, input_dim)
    
    for i in range(num_tasks):
        for j in range(num_tasks):
            decoder_weights_j_of_top_i = split_decoder_weights[features_per_task[i], j]
            dec_norms = decoder_weights_j_of_top_i.norm(dim=-1).mean().item()
            norms_evolution[i].append(dec_norms)
    
    return dict(norms_evolution)


def compute_cossim_evolution(
    sae: torch.nn.Module,
    num_tasks: int,
    input_dim: int,
    features_per_task: Dict[int, torch.Tensor],
) -> Dict[int, List[float]]:
    """
    Compute cosine similarity between consecutive task decoder weights.
    First task has similarity 1.0 (no previous task).
    """
    cossim_evolution = defaultdict(list)
    split_decoder_weights = sae.dictionary._weights.view(-1, num_tasks, input_dim)
    
    for i in range(num_tasks):
        for j in range(num_tasks):
            if j == 0:
                cossim_evolution[i].append(1.0)
            else:
                decoder_weights_j_of_top_i = split_decoder_weights[features_per_task[i], j]
                decoder_weights_prev_of_top_i = split_decoder_weights[features_per_task[i], j - 1]
                cos_sims = F.cosine_similarity(
                    decoder_weights_j_of_top_i, 
                    decoder_weights_prev_of_top_i, 
                    dim=-1
                )
                cossim_evolution[i].append(cos_sims.mean().item())
    
    return dict(cossim_evolution)


def compute_gammas_evolution(
    sae: torch.nn.Module,
    classifier_weights_per_task: Dict[int, torch.Tensor],
    num_tasks: int,
    input_dim: int,
    features_per_task: Dict[int, torch.Tensor],
    device: str = "cuda",
) -> Dict[int, List[float]]:
    """
    Compute gamma (decoder @ classifier) evolution for top features.
    
    Args:
        sae: Trained SAE model
        classifier_weights_per_task: Dict mapping task_id -> classifier weights [n_classes, d_model]
        num_tasks: Number of tasks
        input_dim: Per-task hidden dimension
        features_per_task: Top feature indices per task
        device: Computation device
        
    Returns:
        Dict mapping task -> list of mean absolute gamma across stages
    """
    gammas_evolution = defaultdict(list)
    split_decoder_weights = sae.dictionary._weights.view(-1, num_tasks, input_dim)
    
    for i in range(num_tasks):
        classifier_weights_i = classifier_weights_per_task[i].to(device)
        
        for j in range(num_tasks):
            decoder_weights_j_of_top_i = split_decoder_weights[features_per_task[i], j]
            gamma = einsum(
                decoder_weights_j_of_top_i, 
                classifier_weights_i,
                "n_concepts d_model, n_classes d_model -> n_concepts n_classes"
            )
            gammas_evolution[i].append(gamma.abs().mean().item())
    
    return dict(gammas_evolution)


def compute_betas_evolution(
    betas_json: Dict[str, Any],
    num_tasks: int,
    features_per_task: Dict[int, torch.Tensor],
) -> Dict[int, List[float]]:
    """
    Compute mean absolute beta evolution for top features.
    
    Args:
        betas_json: Loaded betas JSON data
        num_tasks: Number of tasks
        features_per_task: Top feature indices per task
        
    Returns:
        Dict mapping task -> list of mean absolute beta across stages
    """
    betas_evolution = defaultdict(list)
    
    for t in range(num_tasks):
        for s in range(num_tasks):
            beta_val = torch.tensor(betas_json.get(str(s), []))
            
            # Handle 2D betas (n_features, n_classes)
            if beta_val.ndim == 2 and beta_val.shape[1] > 1:
                beta_sel = beta_val[features_per_task[t], 1] if features_per_task[t].numel() > 0 else torch.tensor([])
            else:
                beta_sel = beta_val[features_per_task[t]] if features_per_task[t].numel() > 0 else torch.tensor([])
            
            mean_val = torch.mean(torch.abs(beta_sel)).item() if beta_sel.numel() > 0 else 0.0
            betas_evolution[t].append(mean_val)
    
    return dict(betas_evolution)


def compute_capacity_gamma_evolution(
    capacities_evolution: Dict[int, List[float]],
    gammas_evolution: Dict[int, List[float]],
    device: str = "cuda",
) -> Dict[int, List[float]]:
    """
    Compute capacity-weighted gamma per task and stage.
    
    Args:
        capacities_evolution: Capacity values per task/stage
        gammas_evolution: Gamma values per task/stage
        device: Computation device
        
    Returns:
        Dict mapping task -> list of capacity * gamma values
    """
    out = defaultdict(list)
    
    for t in capacities_evolution.keys():
        caps_list = capacities_evolution.get(t, [])
        gams_list = gammas_evolution.get(t, [])
        n = max(len(caps_list), len(gams_list))
        
        for s in range(n):
            cap_val = caps_list[s] if s < len(caps_list) else 0.0
            gam_val = gams_list[s] if s < len(gams_list) else 0.0
            
            cap_t = torch.tensor(cap_val, device=device)
            gam_t = torch.tensor(gam_val, device=device)
            
            weighted = (cap_t * gam_t).item()
            out[t].append(weighted)
    
    return dict(out)


def compute_activation_variance_evolution(
    variances_json: Dict[str, Any],
    num_tasks: int,
    features_per_task: Dict[int, torch.Tensor],
) -> Dict[int, List[float]]:
    """
    Compute activation variance from covariance diagonal per task/stage.
    
    Args:
        variances_json: Loaded variances/covariances JSON data
        num_tasks: Number of tasks
        features_per_task: Top feature indices per task
        
    Returns:
        Dict mapping task -> list of variance sums across stages
    """
    out = defaultdict(list)
    
    for t in range(num_tasks):
        for s in range(num_tasks):
            cov_val = variances_json.get(str(s))
            
            if cov_val is None:
                out[t].append(0.0)
                continue
            
            arr = np.array(cov_val)
            
            # Extract diagonal from covariance matrix
            if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                diag = np.diag(arr)
            elif arr.ndim == 1:
                diag = arr
            else:
                diag = arr.flatten()
            
            feats = features_per_task.get(t, torch.tensor([], dtype=torch.long))
            feats_np = feats.detach().cpu().numpy() if isinstance(feats, torch.Tensor) else np.array(feats, dtype=int)
            
            if feats_np.size == 0:
                out[t].append(float(np.sum(diag)))
            else:
                valid_idx = feats_np[feats_np < diag.size]
                if valid_idx.size == 0:
                    out[t].append(float(np.sum(diag)))
                else:
                    out[t].append(float(np.sum(diag[valid_idx])))
    
    return dict(out)


def select_top_features(
    importance_json: Dict[str, Any],
    num_tasks: int,
    top_k: int = 5,
    filter_unique: bool = False,
) -> Dict[int, torch.Tensor]:
    """
    Select top-k features per task based on importance scores.
    
    Args:
        importance_json: Loaded importance JSON data
        num_tasks: Number of tasks
        top_k: Number of top features to select per task
        filter_unique: If True, keep only features unique to one task
        
    Returns:
        Dict mapping task_id -> tensor of feature indices
    """
    from collections import Counter
    
    features_per_task: Dict[int, torch.Tensor] = {}
    
    for t in range(num_tasks):
        vals = torch.tensor(importance_json.get(str(t), []))
        k = min(top_k, vals.numel()) if vals.numel() > 0 else 0
        
        if k > 0:
            idxs = vals.topk(k=k, largest=True).indices
        else:
            idxs = torch.tensor([], dtype=torch.long)
        
        features_per_task[t] = idxs
    
    if filter_unique:
        sets_per_task = {t: set(v.tolist()) for t, v in features_per_task.items()}
        counts = Counter(elem for s in sets_per_task.values() for elem in s)
        specific_features = {f for f, c in counts.items() if c == 1}
        
        for t in range(num_tasks):
            features_per_task[t] = torch.tensor(
                sorted(list(sets_per_task[t] & specific_features)), 
                dtype=torch.long
            )
    
    return features_per_task
