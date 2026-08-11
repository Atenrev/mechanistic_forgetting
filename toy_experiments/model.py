"""Neural network model for continual learning experiments.

This module defines the ContinualLearningModel with a trainable encoder (Phi)
and task-specific heads.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple


class FeatureReaderModel(nn.Module):
    """Neural network with trainable encoder and task-specific heads.
    
    Architecture:
        - Encoder (Phi): Multi-layer network mapping input features to embeddings
        - Heads: Task-specific linear layers for each task
    
    Args:
        n_features: Number of input features
        m_dims: Embedding dimension
        n_tasks: Number of tasks
        n_heads_per_task: Number of output heads per task
        phi_depth: Number of layers in the encoder
        phi_nonlinear: Whether to use ReLU activations between encoder layers
        study_layer: Layer index to study for analysis (1-indexed)
    """

    def __init__(
        self,
        n_features: int,
        m_dims: int, 
        n_tasks: int, 
        n_heads_per_task: int = 1, 
        phi_depth: int = 1, 
        phi_nonlinear: bool = True,
        study_layer: int = 1
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.m_dims = m_dims
        self.n_tasks = n_tasks
        self.n_heads_per_task = n_heads_per_task
        self.phi_depth = max(1, int(phi_depth))
        self.phi_nonlinear = bool(phi_nonlinear)
        self.study_layer = study_layer

        # Build encoder Phi dynamically based on depth and nonlinearity
        self.encoder = self._build_encoder()

        # Task-specific heads: one linear layer per task
        self.heads: nn.ModuleList = nn.ModuleList([
            nn.Linear(m_dims, n_heads_per_task, bias=False)
            for _ in range(n_tasks)
        ])

    def _build_encoder(self) -> nn.Sequential:
        """Build the encoder network based on configuration."""
        layers = []
        for layer_idx in range(self.phi_depth):
            in_dim = self.n_features if layer_idx == 0 else self.m_dims
            out_dim = self.m_dims
            layers.append(nn.Linear(in_dim, out_dim, bias=False))
            
            # Add ReLU after every layer except the last (when nonlinear is enabled)
            if self.phi_nonlinear and layer_idx != (self.phi_depth - 1):
                layers.append(nn.ReLU())
        
        return nn.Sequential(*layers)

    def forward(self, features: torch.Tensor, task_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for a specific task.
        
        Args:
            features: Input tensor of shape (batch_size, n_features)
            task_id: Index of the task to use
            
        Returns:
            output: Predictions of shape (batch_size,) or (batch_size, n_heads)
            activations: Encoder output of shape (batch_size, m_dims)
        """
        activations = self.encoder(features)
        output = self.heads[task_id](activations)
        return output.squeeze(), activations

    def get_encoder_matrix(self) -> np.ndarray:
        """Get the effective encoder matrix Phi up to study_layer.
        
        Returns:
            Phi matrix of shape (m_dims, n_features)
        """
        device = next(self.parameters()).device
        with torch.no_grad():
            x = torch.eye(self.n_features).to(device)
            if self.phi_nonlinear:
                phi_tensor = self.encoder[:2 * self.study_layer](x)
            else:
                phi_tensor = self.encoder[:self.study_layer](x)
            phi_array = phi_tensor.cpu().numpy()
        return phi_array.T  # Shape: (m_dims, n_features)

    def get_head_weights(self, task_id: int, head_id: Optional[int] = None) -> np.ndarray:
        """Get weights for a specific task head.
        
        Args:
            task_id: Index of the task
            head_id: Optional specific head index within the task
            
        Returns:
            Weight array of shape (n_heads, m_dims) or (m_dims,) if head_id given
        """
        w = self.heads[task_id].weight.detach().cpu()
        if head_id is not None:
            w = w[head_id, :]
        return np.asarray(w.tolist())
