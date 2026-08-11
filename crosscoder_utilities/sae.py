"""
SAE/Crosscoder model creation and training utilities.
"""

import gc
import logging
from typing import Dict, Any, List
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader, TensorDataset
from einops import rearrange

from mechanistic_avalanche.configs.vit_experiments import SAEConfig


logger = logging.getLogger(__name__)


def _get_l1_coeff(step_counter: int, total_steps: int, l1_scheduler: float = 0.05, 
                  max_l1_coeff: float = 0.001) -> float:
    """
    Linearly increases L1 coefficient from 0 to max_l1_coeff over the first 
    l1_scheduler * total_steps steps, then keeps it constant.
    """
    if step_counter < l1_scheduler * total_steps:
        return max_l1_coeff * step_counter / (l1_scheduler * total_steps)
    else:
        return max_l1_coeff


def create_sae(
    sae_config: SAEConfig,
    device: str,
) -> torch.nn.Module:
    """
    Create an SAE model based on the configuration.
    
    Args:
        sae_config: SAE configuration
        device: Device for the model
        
    Returns:
        SAE model
    """
    from overcomplete.sae import TopKSAE, BatchTopKSAE, JumpSAE
    
    if sae_config.architecture == 'TopKSAE':
        return TopKSAE(
            sae_config.input_dim,
            nb_concepts=sae_config.nb_concepts,
            top_k=sae_config.sparse_factor,
            device=device,
        )
    elif sae_config.architecture == 'BatchTopKSAE':
        top_k = sae_config.sparse_factor * sae_config.batch_size
        return BatchTopKSAE(
            sae_config.input_dim,
            nb_concepts=sae_config.nb_concepts,
            top_k=top_k,
            device=device,
        )
    elif sae_config.architecture == 'JumpSAE':
        return JumpSAE(
            sae_config.input_dim,
            nb_concepts=sae_config.nb_concepts,
            bandwith=1e-2,
            kernel='silverman',
            device=device,
        )
    else:
        raise ValueError(f"Unknown SAE architecture: {sae_config.architecture}")


def create_training_criterion(
    num_tasks: int,
    total_updates: int,
    max_l1_coeff: float,
):
    """
    Create the training criterion for SAE.
    
    Args:
        num_tasks: Number of tasks
        total_updates: Total number of training updates
        max_l1_coeff: Maximum L1 coefficient
        
    Returns:
        Criterion function
    """
    step_counter = [0]
    
    def criterion(x, x_hat, pre_codes, codes, dictionary):
        # Split input by tasks
        input_dim = x.shape[-1] // num_tasks
        x_task = x.view(-1, num_tasks, input_dim)
        x_hat_task = x_hat.view(-1, num_tasks, input_dim)
        
        # Reconstruction loss
        mse = (x_task - x_hat_task).square().mean(dim=(0, -1)).sum()
        
        # L1 regularization with warmup
        l1_coeff = _get_l1_coeff(
            step_counter[0],
            total_steps=total_updates,
            max_l1_coeff=max_l1_coeff,
        )
        dictionary_split = dictionary.view(-1, num_tasks, input_dim)
        total_decoder_norm = torch.norm(dictionary_split, p=1, dim=-1).sum(-1)
        l1_loss = (codes * total_decoder_norm).sum(dim=1).mean()
        
        # Reanimation loss for dead neurons
        is_dead = ((codes > 0).sum(dim=0) == 0).float().detach()
        reanim_loss = (pre_codes * is_dead[None, :]).mean()
        
        loss = mse + l1_coeff * l1_loss - 5e-4 * reanim_loss
        step_counter[0] += 1
        
        return loss
    
    return criterion


def train_sae_model(
    sae: torch.nn.Module,
    activations: torch.Tensor,
    sae_config: SAEConfig,
    num_tasks: int,
    device: str,
) -> Dict[str, Any]:
    """
    Train the SAE model on stacked activations.
    
    Args:
        sae: SAE model to train
        activations: Stacked activations [n_samples, num_tasks * hidden_dim]
        sae_config: SAE configuration
        num_tasks: Number of tasks
        device: Device for training
        
    Returns:
        Training logs dictionary
    """
    from overcomplete.sae import train_sae
    
    # Create dataloader
    dataset = TensorDataset(activations)
    dataloader = DataLoader(
        dataset,
        batch_size=sae_config.batch_size,
        shuffle=True,
    )
    
    # Calculate total updates for L1 scheduling
    total_updates = (len(activations) // sae_config.batch_size) * sae_config.epochs
    
    logger.info(f"Total training updates: {total_updates}")
    
    # Create optimizer and criterion
    optimizer = torch.optim.Adam(sae.parameters(), lr=sae_config.lr)
    criterion = create_training_criterion(
        num_tasks=num_tasks,
        total_updates=total_updates,
        max_l1_coeff=sae_config.max_l1_coeff,
    )
    
    # Train
    logger.info("Training SAE...")
    logs = train_sae(
        sae,
        dataloader,
        criterion,
        optimizer,
        nb_epochs=sae_config.epochs,
        device=device,
    )
    logger.info("SAE training complete!")
    
    return logs


def compute_codes(
    sae: torch.nn.Module,
    activations: torch.Tensor,
    image_size: int,
    patch_size: int,
    device: str,
    batch_size: int = 256,
) -> torch.Tensor:
    """
    Compute SAE codes from activations.
    
    Args:
        sae: Trained SAE model
        activations: Stacked activations [n_samples * n_patches, hidden_dim]
        image_size: Original image size
        patch_size: Patch size
        device: Device for computation
        batch_size: Batch size for encoding
        
    Returns:
        Codes tensor [n_samples, width, height, n_concepts]
    """
    dataset = TensorDataset(activations)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    sae.eval()
    codes_list = []
    
    with torch.no_grad():
        for (x,) in dataloader:
            _, codes_batch = sae.encode(x.to(device))
            codes_list.append(codes_batch.cpu())
    
    codes_flat = torch.cat(codes_list, dim=0)
    
    # Reshape to spatial layout
    w = image_size // patch_size
    h = image_size // patch_size
    codes = rearrange(codes_flat, '(n w h) d -> n w h d', w=w, h=h)
    
    torch.cuda.empty_cache()
    gc.collect()
    
    return codes


def save_sae_checkpoint(
    sae: torch.nn.Module,
    sae_config: SAEConfig,
    logs: Dict[str, Any],
    save_path: str,
) -> None:
    """
    Save SAE checkpoint to disk.
    
    Args:
        sae: Trained SAE model
        sae_config: SAE configuration
        logs: Training logs
        save_path: Path to save checkpoint
    """
    checkpoint = {
        'model_state_dict': sae.state_dict(),
        'avg_loss': logs.get('avg_loss', 0),
        'r2': logs.get('r2', 0),
        'sae_config': asdict(sae_config),
    }
    
    if sae_config.architecture == 'BatchTopKSAE' and hasattr(sae, 'running_threshold'):
        checkpoint['running_threshold'] = sae.running_threshold.detach().cpu()
    
    torch.save(checkpoint, save_path)
    logger.info(f"SAE checkpoint saved to {save_path}")
