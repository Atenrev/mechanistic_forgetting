"""
ViT Classifier model for Avalanche-based continual learning experiments.
Ported from real_models/vit.py to work with Avalanche framework.
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Dict, Any, Union
from transformers import ViTModel, ViTConfig


class MultiHeadClassifier(nn.Module):
    """
    Base class for multi-head classifiers used in continual learning.
    Each head corresponds to a different task.
    """
    
    def __init__(self, num_classes: List[int]):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Linear(self._head_input_dim(), output_dim) 
            for output_dim in num_classes
        ])
        self.head_in_use = self.heads[0]  # by default use the first head
        self.current_head_idx = 0

    def _head_input_dim(self) -> int:
        raise NotImplementedError("Subclasses must implement _head_input_dim()")

    def switch_head(self, head: int) -> None:
        """Switch to a different classification head for a specific task."""
        self.head_in_use = self.heads[head]
        self.current_head_idx = head

    def add_head(self, num_classes: int) -> None:
        """Add a new classification head for a new task."""
        new_head = nn.Linear(self._head_input_dim(), num_classes)
        self.heads.append(new_head)


class ViTClassifier(MultiHeadClassifier):
    """
    Vision Transformer classifier with multi-head support for continual learning.
    Uses HuggingFace's ViT implementation as the backbone.
    """
    
    def __init__(
        self, 
        config: ViTConfig, 
        num_classes: List[int],
        pretrained: bool = False,
        pretrained_name: str = "google/vit-base-patch16-224"
    ):
        self.model_type = "vit"
        self.hidden_dim = config.hidden_size
        self.config = config
        super().__init__(num_classes)
        
        if pretrained:
            self.vit = ViTModel.from_pretrained(pretrained_name)
        else:
            self.vit = ViTModel(config)

    def _head_input_dim(self) -> int:
        return self.hidden_dim

    def forward(
        self, 
        x: torch.Tensor, 
        layer_hidden_states: int = -1,
        return_hidden_states: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the ViT model.
        
        Args:
            x: Input images [batch_size, channels, height, width]
            layer_hidden_states: Which layer's hidden states to return (-1 for last)
            return_hidden_states: Whether to return hidden states
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
            token_hidden_states: Optional token hidden states (if return_hidden_states=True)
        """
        vit_output = self.vit(x, output_hidden_states=True)
        
        # Use CLS token from last hidden state for classification
        input_classifier = vit_output.hidden_states[-1][:, 0]
        logits = self.head_in_use(input_classifier)
        
        if return_hidden_states:
            # Return token hidden states (excluding CLS token)
            token_hidden_states = vit_output.hidden_states[layer_hidden_states][:, 1:]
            return logits, token_hidden_states
        
        return logits

    def get_features(
        self, 
        x: torch.Tensor, 
        layer: int = -1
    ) -> torch.Tensor:
        """
        Get intermediate features from a specific layer.
        
        Args:
            x: Input images
            layer: Which layer to extract features from
            
        Returns:
            Token hidden states from the specified layer
        """
        vit_output = self.vit(x, output_hidden_states=True)
        return vit_output.hidden_states[layer][:, 1:]  # Exclude CLS token
    
    @classmethod
    def from_pretrained(cls, checkpoint: Union[str, Dict[str, torch.Tensor]]):
        """
        Factory method to load either a Single-Head or Multi-Head ViTClassifier 
        from a checkpoint path or state dict.
        """
        # 1. Load the state dict
        if isinstance(checkpoint, str):
            state_dict = torch.load(checkpoint, map_location='cpu')
        else:
            state_dict = checkpoint

        # Handle nested state dicts (e.g., PyTorch Lightning checkpoints)
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']

        # 2. Infer configuration from the ViT weights
        config = _infer_vit_config(state_dict)

        # 3. Detect architecture and instantiate
        is_multi_head = any(k.startswith('heads.') for k in state_dict.keys())

        if is_multi_head:
            # Multi-head: Infer number of classes per head
            state_dict = remap_head_indices(state_dict)
            head_keys = [k for k in state_dict.keys() if k.startswith('heads.') and k.endswith('.bias')]
            num_heads = len(head_keys)
            num_classes = [state_dict[f'heads.{i}.bias'].shape[0] for i in range(num_heads)]
            
            model = cls(config=config, num_classes=num_classes, pretrained=False)
        else:
            # Single-head: Infer total number of classes
            num_classes = state_dict['classifier.bias'].shape[0]
            model = ViTClassifierSingleHead(config=config, num_classes=num_classes, pretrained=False)

        # 4. Load weights
        model.load_state_dict(state_dict)
        return model


class ViTClassifierSingleHead(nn.Module):
    """
    Single-head ViT classifier for class-incremental learning.
    Compatible with Avalanche's incremental classifier utilities.
    """
    
    def __init__(
        self, 
        config: ViTConfig, 
        num_classes: int,
        pretrained: bool = False,
        pretrained_name: str = "google/vit-base-patch16-224"
    ):
        super().__init__()
        self.model_type = "vit"
        self.hidden_dim = config.hidden_size
        self.config = config
        
        if pretrained:
            self.vit = ViTModel.from_pretrained(pretrained_name)
        else:
            self.vit = ViTModel(config)
        
        self.classifier = nn.Linear(self.hidden_dim, num_classes)

    def forward(
        self, 
        x: torch.Tensor,
        layer_hidden_states: int = -1,
        return_hidden_states: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass returning only logits."""
        vit_output = self.vit(x, output_hidden_states=True)
        
        # Use CLS token from last hidden state for classification
        input_classifier = vit_output.last_hidden_state[:, 0]
        logits = self.classifier(input_classifier)
        
        if return_hidden_states:
            # Return token hidden states (excluding CLS token)
            token_hidden_states = vit_output.hidden_states[layer_hidden_states][:, 1:]
            return logits, token_hidden_states
        
        return logits

    def get_features(
        self, 
        x: torch.Tensor, 
        layer: int = -1
    ) -> torch.Tensor:
        """Get intermediate features from a specific layer."""
        vit_output = self.vit(x, output_hidden_states=True)
        return vit_output.hidden_states[layer][:, 1:]


# Default ViT configurations for different datasets
def get_vit_config_for_dataset(dataset_name: str) -> ViTConfig:
    """
    Get a default ViT configuration for a given dataset.
    
    Args:
        dataset_name: Name of the dataset (cifar10, mnist, fashion_mnist, etc.)
        
    Returns:
        ViTConfig appropriate for the dataset
    """
    name = dataset_name.lower().strip()
    
    if name in {"cifar10", "cifar-10", "cifar"}:
        return ViTConfig(
            image_size=224,
            num_channels=3,
            patch_size=16,
            hidden_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            intermediate_size=256,
        )
    elif name in {"cifar100", "cifar-100"}:
        return ViTConfig(
            image_size=224,
            num_channels=3,
            patch_size=16,
            hidden_size=128,
            num_hidden_layers=8,
            num_attention_heads=4,
            intermediate_size=256,
        )
    elif name in {"mnist"}:
        return ViTConfig(
            image_size=224,
            num_channels=3,  # MNIST is converted to 3 channels
            patch_size=16,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
        )
    elif name in {"fashion_mnist", "fashion-mnist", "fashionmnist", "fmnist"}:
        return ViTConfig(
            image_size=224,
            num_channels=3,
            patch_size=16,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
        )
    else:
        # Default config for unknown datasets
        return ViTConfig(
            image_size=224,
            num_channels=3,
            patch_size=16,
            hidden_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            intermediate_size=256,
        )
        
        
def _infer_vit_config(state_dict: Dict[str, torch.Tensor]) -> ViTConfig:
    """Infers ViTConfig parameters directly from weight tensor shapes."""
    # Hidden size from position embeddings: [1, seq_len, hidden_size]
    hidden_size = state_dict['vit.embeddings.position_embeddings'].shape[2]
    
    # Patch size from patch embeddings: [hidden_size, channels, patch_h, patch_w]
    patch_weight = state_dict['vit.embeddings.patch_embeddings.projection.weight']
    num_channels = patch_weight.shape[1]
    patch_size = patch_weight.shape[2] # Assuming square patches
    
    # Infer intermediate size from the first layer's feed-forward network
    # Shape is [intermediate_size, hidden_size]
    intermediate_size = state_dict['vit.encoder.layer.0.intermediate.dense.weight'].shape[0]
    
    # Count hidden layers by finding max layer index
    layer_keys = [k for k in state_dict.keys() if k.startswith('vit.encoder.layer.')]
    num_hidden_layers = max([int(k.split('.')[3]) for k in layer_keys]) + 1
    
    # Infer attention heads (standard mapping based on hidden size, usually hidden_size // 64)
    num_attention_heads = hidden_size // 64 if hidden_size >= 64 else 4

    # Calculate image size from sequence length (seq_len - 1 CLS token)
    seq_len = state_dict['vit.embeddings.position_embeddings'].shape[1]
    num_patches = seq_len - 1
    image_size = int((num_patches ** 0.5) * patch_size)

    return ViTConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        patch_size=patch_size,
        num_channels=num_channels,
        image_size=image_size,
        intermediate_size=intermediate_size  # <-- Now explicitly set
    )


def remap_head_indices(model_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remap head indices in model state dict if it has 6 heads (0 to 5).
    
    Removes head 0 and renumbers remaining heads (1->0, 2->1, etc.).
    This handles the case where models have an extra initial head that
    needs to be removed for proper task alignment.
    
    Args:
        model_state: Model state dictionary
        
    Returns:
        Remapped state dict if 6 heads found, otherwise original state dict
    """
    if 'heads.5.weight' not in model_state:
        return model_state
    
    new_state_dict = {}
    for k, v in model_state.items():
        if k.startswith('heads.0.'):
            # Skip head 0
            continue
        new_key = k
        if k.startswith('heads.'):
            parts = k.split('.')
            head_index = int(parts[1])
            if head_index > 0:
                new_head_index = head_index - 1
                new_key = 'heads.' + str(new_head_index) + '.' + '.'.join(parts[2:])
        new_state_dict[new_key] = v
    
    return new_state_dict