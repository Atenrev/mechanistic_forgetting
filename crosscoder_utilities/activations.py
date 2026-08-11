"""
Activation extraction utilities for crosscoder training.
"""

import gc
from typing import Optional, Dict, Any, List
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from einops import rearrange

from mechanistic_avalanche.models import ViTClassifier, ViTClassifierSingleHead
from mechanistic_avalanche.models.vit_classifier import remap_head_indices


class ActivationExtractor:
    """
    Extracts activations from ViT models for crosscoder training.
    """
    
    def __init__(
        self,
        device: str = "cuda",
    ):
        """
        Initialize the activation extractor.
        
        Args:
            model_config: ViT model configuration
            num_classes_per_head: Number of classes per classification head
            device: Device for computation
        """
        self.device = device
    
    def _extract_activations(
        self,
        model: torch.nn.Module,
        data_loader: DataLoader,
        layer: int,
        max_samples: Optional[int],
    ) -> torch.Tensor:
        """
        Extract activations from a model.
        
        Args:
            model: The model to extract from
            data_loader: DataLoader for input data
            layer: Which layer to extract from
            max_samples: Maximum number of samples
            
        Returns:
            Tensor of activations [n_samples * n_patches, hidden_dim]
        """
        all_activations = []
        count = 0
        
        with torch.no_grad():
            for x, _ in data_loader:
                if max_samples is not None and count >= max_samples:
                    break
                
                x = x.to(self.device)
                
                # Get hidden states from the ViT
                if hasattr(model, 'get_features'):
                    # get_features already excludes CLS token
                    h = model.get_features(x, layer=layer)
                else:
                    vit_output = model.vit(x, output_hidden_states=True)
                    h = vit_output.hidden_states[layer]
                    # Skip CLS token if present (only needed for raw vit output)
                    if h.shape[1] > 1:
                        h = h[:, 1:, :]
                
                all_activations.append(h.cpu())
                count += x.shape[0]
        
        # Concatenate and flatten
        acts = torch.cat(all_activations, dim=0)
        
        if len(acts.shape) == 3:
            acts = rearrange(acts, 'n t d -> (n t) d')
        
        torch.cuda.empty_cache()
        gc.collect()
        
        return acts
    
    def extract_from_checkpoint(
        self,
        checkpoint: Dict[str, Any],
        data_loader: DataLoader,
        layer: int = -1,
        max_samples: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Extract activations from a single checkpoint.
        
        Args:
            checkpoint: Model checkpoint dictionary
            data_loader: DataLoader for input data
            head_id: Which classification head to use
            layer: Which layer to extract activations from (-1 = last)
            max_samples: Maximum number of samples (None = use all)
            
        Returns:
            Tensor of activations [n_samples * n_patches, hidden_dim]
        """
        model = ViTClassifier.from_pretrained(checkpoint).to(self.device)
        model.eval()
        
        activations = self._extract_activations(model, data_loader, layer, max_samples)
        
        del model
        torch.cuda.empty_cache()
        
        return activations
    
    def extract_stacked_activations(
        self,
        checkpoints: Dict[int, Dict[str, Any]],
        data_loader: DataLoader,
        layer: int = -1,
        max_samples: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Extract and stack activations from all task checkpoints.
        
        Args:
            checkpoints: Dictionary mapping exp_id to checkpoint
            data_loader: DataLoader for input data
            layer: Which layer to extract activations from
            max_samples: Maximum number of samples
            
        Returns:
            Stacked activations [n_samples * n_patches, num_tasks * hidden_dim]
        """
        stacked = None
        
        for exp_id in tqdm(sorted(checkpoints.keys())):            
            # Skip initial checkpoint (exp_id=0)
            if exp_id == 0 and len(checkpoints) > 1:
                continue
                        
            acts = self.extract_from_checkpoint(
                checkpoint=checkpoints[exp_id],
                data_loader=data_loader,
                layer=layer,
                max_samples=max_samples,
            )
            
            if stacked is None:
                stacked = acts
            else:
                stacked = torch.cat((stacked, acts), dim=1)
        
        return stacked
