import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from typing import List, Tuple
from tqdm import tqdm

from .crosscoder import Crosscoder


def get_backbone(model: nn.Module, last_layer_idx: int) -> Tuple[nn.Module, nn.Module]:
    """
    Extracts a backbone consisting of all layers up until `last_layer_idx`
    (exclusive, like Python slicing).

    Works if `model` has a `children()` that can be indexed, e.g. nn.Sequential.
    """
    device = next(model.parameters()).device
    
    # If model has a 'backbone' attribute, return it directly
    if hasattr(model, 'backbone') and isinstance(model.backbone, nn.Module):
        return model.backbone, model.head

    # Otherwise, extract layers up to last_layer_idx
    layers = list(model.children())
    if last_layer_idx > len(layers):
        raise ValueError(f"Index {last_layer_idx} is out of range, model only has {len(layers)} layers.")
    
    backbone = nn.Sequential(*layers[:last_layer_idx]).to(device)
    head = nn.Sequential(*layers[last_layer_idx:]).to(device)
    return backbone, head[0]


@torch.no_grad()
def compute_decoder_analysis(crosscoder, dataloader, top_k_features=10000):
    device = next(crosscoder.parameters()).device
    crosscoder.eval()

    decoder_vectors = crosscoder.decoder_vectors
    decoder_a_weights = decoder_vectors['model_a']
    decoder_b_weights = decoder_vectors['model_b']

    # Norms
    decoder_norms_a = torch.norm(decoder_a_weights, dim=0).cpu().numpy()
    decoder_norms_b = torch.norm(decoder_b_weights, dim=0).cpu().numpy()
    total_norms = decoder_norms_a + decoder_norms_b + 1e-8
    relative_norms = decoder_norms_b / total_norms

    # Cosine similarity
    cosine_similarities = torch.nn.functional.cosine_similarity(
        decoder_a_weights, decoder_b_weights, dim=0
    ).cpu().numpy()

    # Activation frequencies
    activation_frequencies = np.zeros(crosscoder.n_features)
    for x_a, x_b in dataloader:
        x_a, x_b = x_a.to(device), x_b.to(device)
        outputs = crosscoder.encode(x_a, x_b)
        activation_frequencies += (outputs > 0).sum(dim=0).cpu().numpy()
    activation_frequencies /= len(dataloader.dataset)

    # Top-k selection
    n_features = len(activation_frequencies)
    if n_features < top_k_features:
        top_k_features = n_features

    sorted_indices = np.argsort(activation_frequencies)[::-1]
    top_indices = sorted_indices[:top_k_features]

    feature_ranks = np.arange(1, len(top_indices) + 1)

    # Sorted versions
    relative_norms_sorted = relative_norms[top_indices]
    cosine_similarities_sorted = cosine_similarities[top_indices]
    activation_frequencies_sorted = activation_frequencies[top_indices]

    return {
        # Full unsorted vectors
        'relative_norms': relative_norms,
        'cosine_similarities': cosine_similarities,
        'activation_frequencies': activation_frequencies,

        # Sorted (restricted to top_k by activation frequency)
        'relative_norms_sorted': relative_norms_sorted,
        'cosine_similarities_sorted': cosine_similarities_sorted,
        'activation_frequencies_sorted': activation_frequencies_sorted,
        'feature_ranks': feature_ranks,
        'top_indices': top_indices,
    }
    
    
def plot_decoder_analysis(results, results_dir):
    relative_norms_sorted = results['relative_norms_sorted']
    cosine_similarities_sorted = results['cosine_similarities_sorted']
    activation_frequencies_sorted = results['activation_frequencies_sorted']

    # ---------------- Plot 1: Relative decoder norm strength ----------------
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    n_bins_norm = 50
    hist_norm, bin_edges_norm = np.histogram(
        relative_norms_sorted, bins=n_bins_norm, range=(0, 1)
    )
    bin_centers_norm = (bin_edges_norm[:-1] + bin_edges_norm[1:]) / 2
    bin_width_norm = bin_edges_norm[1] - bin_edges_norm[0]
    colors_norm = plt.cm.coolwarm(bin_centers_norm)
    ax1.bar(bin_centers_norm, hist_norm, width=bin_width_norm * 0.8,
            color=colors_norm, alpha=0.7)
    ax1.axvline(x=0.5, color='black', linestyle='--', alpha=0.7, label='Equal Norms')
    ax1.set_ylabel('Number of Features')
    ax1.set_xlabel('Relative Decoder Norm Strength (0=Model A, 1=Model B)')
    ax1.set_title('Relative Norm Strength Distribution')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(0, 1)
    fig1.tight_layout()
    fig1.savefig(os.path.join(results_dir, 'relative_norm_strength.png'))
    plt.close(fig1)

    # ---------------- Plot 2: Cosine similarity distribution ----------------
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    n_bins = 100
    hist, bin_edges = np.histogram(
        cosine_similarities_sorted, bins=n_bins, range=(-1, 1)
    )
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = bin_edges[1] - bin_edges[0]
    colors_sim = plt.cm.RdYlGn((bin_centers + 1) / 2)

    nonzero_mask = hist > 0
    hist_nonzero = hist[nonzero_mask]
    bin_centers_nonzero = bin_centers[nonzero_mask]
    colors_sim_nonzero = colors_sim[nonzero_mask]
    density = hist_nonzero / np.sum(hist_nonzero) / bin_width

    ax2.bar(bin_centers_nonzero, density, width=bin_width * 0.8,
            color=colors_sim_nonzero, alpha=0.7)
    ax2.axvline(x=0.0, color='red', linestyle='--', alpha=0.7, label='Orthogonal')
    ax2.axvline(x=1.0, color='green', linestyle='--', alpha=0.7, label='Identical')
    ax2.set_ylabel('Density')
    ax2.set_xlabel('Cosine Similarity between Decoder Vectors')
    ax2.set_title('Decoder Vector Similarity Distribution')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim(-1.1, 1.1)
    fig2.tight_layout()
    fig2.savefig(os.path.join(results_dir, 'decoder_vector_similarity.png'))
    plt.close(fig2)

    # ---------------- Plot 3: Cosine similarity vs relative norm strength ----------------
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    activation_norm = activation_frequencies_sorted
    if np.max(activation_norm) > 0:
        activation_norm = activation_norm / np.max(activation_norm)
    else:
        activation_norm = np.zeros_like(activation_norm)

    ax3.scatter(relative_norms_sorted, cosine_similarities_sorted,
                color="black", alpha=activation_norm**2, edgecolor="none")
    ax3.set_xlim(-0.1, 1.1)
    ax3.set_ylim(-1.1, 1.1)
    ax3.axvline(0.5, color="black", linestyle="--", alpha=0.5)
    ax3.axhline(0.0, color="red", linestyle="--", alpha=0.5)
    ax3.axhline(1.0, color="green", linestyle="--", alpha=0.5)
    ax3.set_xlabel("Relative Decoder Norm Strength (0=A, 1=B)")
    ax3.set_ylabel("Cosine Similarity between Decoder Vectors")
    ax3.set_title("Cosine Similarity vs Relative Norm Strength")
    fig3.tight_layout()
    fig3.savefig(os.path.join(results_dir, 'cosine_vs_relative_norm.png'))
    plt.close(fig3)


@torch.no_grad()
def ablation_feature_importance(crosscoder: Crosscoder, model_a: nn.Module, model_b: nn.Module, dataloader, criterion, device="cuda", num_classes_per_task=None):
    """
    Compute ablation-based feature importances for Model A on dataset A.

    Args:
        crosscoder: trained Crosscoder
        model_a: trained CNN
        dataset_a: DataLoader for dataset A
        criterion: loss function (e.g. nn.CrossEntropyLoss)
        device: computation device
        num_classes_per_task: number of classes per task (if applicable, e.g. in custom scripts)
    Returns:
        importances: torch.Tensor of shape [n_features] with mean Δloss per feature
    """
    crosscoder = crosscoder.to(device)
    model_a = model_a.to(device)
    model_b = model_b.to(device)
    
    # Ensure models are in eval mode
    crosscoder.eval()
    model_a.eval()
    model_b.eval()
    
    # Get the model A's head (last layer)
    backbone_a, head_a = get_backbone(model_a, last_layer_idx=-1)
    backbone_b, _ = get_backbone(model_b, last_layer_idx=-1)
    
    backbone_a.eval()
    backbone_b.eval()
    
    n_features = crosscoder.n_features
    total_importances = torch.zeros(n_features, device=device)

    for batch in tqdm(dataloader):
        if len(batch) == 2:
            x, y = batch
            x, y= x.to(device), y.to(device)
            tid = None
        elif len(batch) == 3:
            x, y, tid = batch
            x, y, tid = x.to(device), y.to(device), tid.to(device)
        
        if num_classes_per_task is not None:
            # If num_classes_per_task is provided, ensure y is in the correct range
            y = y % num_classes_per_task

        # Get activations from model A
        h_a = backbone_a(x)

        # Get activations from model B
        h_b = backbone_b(x)

        # Encode + decode baseline
        out = crosscoder(h_a, h_b)
        z = out["z"]
        h_a_recon = out["x_a_recon"]

        # Get baseline loss (via model A's head)
        if tid is not None:
            logits_recon = head_a(h_a_recon, tid)
        else:
            logits_recon = head_a(h_a_recon)
        baseline_loss = criterion(logits_recon, y).item()

        # Ablate features one by one
        for f in range(n_features):
            z_ablate = z.clone()
            z_ablate[:, f] = 0.0

            h_a_ablate, _ = crosscoder.decode(z_ablate)
            
            if tid is not None:
                logits_ablate = head_a(h_a_ablate, tid)
            else:
                logits_ablate = head_a(h_a_ablate)
            
            loss_ablate = criterion(logits_ablate, y).item()

            delta = loss_ablate - baseline_loss
            total_importances[f] += delta
            
    # Move model a and b back to CPU
    model_a = model_a.to("cpu")
    model_b = model_b.to("cpu")

    # Average over dataset
    importances = total_importances / len(dataloader)
    
    # Normalize to sum to 1. 
    # Note, importances can be negative (if ablating improves performance)
    # We want them to go from 0 to 1, so we shift them by the min value
    importances -= importances.min()
    if importances.sum() > 0:
        importances /= importances.sum()
        
    return importances.detach().cpu()


@torch.no_grad()
def feature_dimensionality(decoder_vectors, importances=None):
    W = decoder_vectors.detach()
    
    G = torch.mm(W.t(), W)
    G2 = G ** 2
    numer = torch.diag(G2)
    denom = G2.sum(dim=1) + 1e-8
    dims = numer / denom
    
    if importances is not None:
        I = importances if isinstance(
            importances, np.ndarray) else importances.detach().cpu().numpy()
        dims_np = dims.cpu().numpy()
        avg_dim = float((dims_np * I).sum() / (I.sum() + 1e-8))
    else:
        avg_dim = float(dims.mean().item())
        
    return avg_dim, dims


def compute_relative_interference(crosscoder, relative_norms=None, fade_threshold=0.2, importances=None, topk=None):
    decoder_a = crosscoder.decoder_vectors["model_a"].detach()
    decoder_b = crosscoder.decoder_vectors["model_b"].detach()

    # If relative_norms is provided, mask out faded features
    if relative_norms is not None:
        mask = np.array(relative_norms) > fade_threshold
        decoder_a = decoder_a[:, mask]
        decoder_b = decoder_b[:, mask]
        if importances is not None:
            importances = importances[mask] if isinstance(importances, np.ndarray) else importances[mask.nonzero()[0]]

    # If topk is specified, select top-k by importance (after masking)
    if importances is not None and topk is not None:
        importances_np = importances if isinstance(importances, np.ndarray) else importances.detach().cpu().numpy()
        topk_idx = np.argsort(np.abs(importances_np))[-topk:]
        decoder_a = decoder_a[:, topk_idx]
        decoder_b = decoder_b[:, topk_idx]

    decoder_a_norm = decoder_a / (decoder_a.norm(dim=0, keepdim=True) + 1e-8)
    decoder_b_norm = decoder_b / (decoder_b.norm(dim=0, keepdim=True) + 1e-8)

    cos_a = torch.mm(decoder_a_norm.t(), decoder_a_norm)
    cos_b = torch.mm(decoder_b_norm.t(), decoder_b_norm)
    cos_a.fill_diagonal_(0)
    cos_b.fill_diagonal_(0)

    interference_a = cos_a.abs().sum().item()
    interference_b = cos_b.abs().sum().item()

    ri = interference_b / (interference_a + 1e-8)
    return interference_a, interference_b, ri


@torch.no_grad()
def compute_feature_rotation(cos_sims, relative_norms=None, fade_threshold=0.2, importances=None):
    if importances is None:
        importances = np.ones_like(cos_sims)
    
    I = importances if isinstance(
        importances, np.ndarray) else importances.detach().cpu().numpy()
    C = cos_sims if isinstance(cos_sims, np.ndarray) else np.array(cos_sims)
    
    if relative_norms is not None:
        mask = np.array(relative_norms) > fade_threshold
        I = I[mask]
        C = C[mask]
    
    if I.sum() == 0:
        return 0.0, 0.0
    
    weighted_avg = 1 - (I * C).sum() / I.sum()
    unweighted_avg = 1 - float(np.mean(C))
    return float(weighted_avg), unweighted_avg


@torch.no_grad()
def compute_feature_fading(relative_norms, threshold_forgotten=0.2, threshold_total=0.8, importances=None) -> Tuple[float, int, int]:
    mask_total = relative_norms <= threshold_total
    mask_forgotten = relative_norms <= threshold_forgotten
    n_forgotten = np.sum(mask_forgotten)
    n_total = np.sum(mask_total)
    
    if importances is not None:
        I = importances if isinstance(
            importances, np.ndarray) else importances.detach().cpu().numpy()
        I_total = I[mask_total]
        I_forgotten = I[mask_forgotten]
        percentage = I_forgotten.sum() / (I_total.sum() + 1e-8) * 100.0
    else:
        percentage = 100.0 * n_forgotten / n_total if n_total > 0 else 0.0
        
    return percentage, n_forgotten, n_total


__all__ = [
    "get_backbone",
    "compute_decoder_analysis",
    "plot_decoder_analysis",
    "ablation_feature_importance",
    "feature_dimensionality",
    "compute_relative_interference",
    "compute_feature_rotation",
    "compute_feature_fading"
]