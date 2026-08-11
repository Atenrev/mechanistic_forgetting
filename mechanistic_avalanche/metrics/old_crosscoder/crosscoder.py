import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict, Tuple


class Crosscoder(nn.Module):
    """
    Crosscoder implementation for analyzing shared and specific features between models.
    Based on: https://transformer-circuits.pub/2024/crosscoders/index.html
    """

    def __init__(self,
                 input_dim_a: int,
                 input_dim_b: int,
                 n_features: int):
        """
        Args:
            input_dim_a: Dimension of model A activations
            input_dim_b: Dimension of model B activations  
            n_features: Number of features
        """
        super().__init__()

        self.input_dim_a: int = input_dim_a
        self.input_dim_b: int = input_dim_b
        self.n_features: int = n_features

        # Encoder
        self.encoder = nn.Linear(input_dim_a + input_dim_b, n_features)

        # Decoder
        self.decoder = nn.Linear(n_features, input_dim_a + input_dim_b)

        # Pre-activation bias
        self.b_enc = nn.Parameter(torch.zeros(self.n_features))
        self.b_dec = nn.Parameter(torch.zeros(input_dim_a + input_dim_b))

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize weights with appropriate scaling
        """
        nn.init.kaiming_uniform_(self.decoder.weight, nonlinearity='relu')

        # Make norm of the decoder 0.1 for each column, separate per layer
        self.decoder.weight.data /= torch.norm(
            self.decoder.weight.data, p=2, dim=0, keepdim=True) * 10.0

        # Initialize encoder weights to be the transpose of decoder weights
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.data.t())

    def encode(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        """
        Encode activations from both models
        """
        # Get raw activations
        z = self.encoder(torch.cat([x_a, x_b], dim=1))

        # Add bias
        z = z + self.b_enc

        # Apply ReLU activation
        return F.relu(z)

    def decode(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode back to original activation spaces
        """
        recon = self.decoder(z)

        # Add bias
        recon = recon + self.b_dec

        # Split back into two parts
        x_a_recon = recon[:, :self.input_dim_a]
        x_b_recon = recon[:, self.input_dim_a:]

        # Return reconstructed activations
        return x_a_recon, x_b_recon

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through crosscoder
        """
        # Encode
        z = self.encode(x_a, x_b)

        # Decode
        x_a_recon, x_b_recon = self.decode(z)

        return {
            'z': z,
            'x_a_recon': x_a_recon,
            'x_b_recon': x_b_recon,
        }

    def get_losses(self,
                   x_a: torch.Tensor,
                   x_b: torch.Tensor,
                   l1_coeff: float = 0.05,
                   ) -> Dict[str, torch.Tensor]:
        """
        Compute crosscoder loss with reconstruction and sparsity terms
        """
        outputs = self.forward(x_a, x_b)

        # Reconstruction losses
        recon_loss_a = F.mse_loss(outputs['x_a_recon'], x_a)
        recon_loss_b = F.mse_loss(outputs['x_b_recon'], x_b)
        recon_loss = recon_loss_a + recon_loss_b

        # Total decoder norm
        total_decoder_norm = torch.norm(self.decoder.weight, p=1, dim=0)

        # L1 loss on the activations
        l1_loss = (outputs['z'] * total_decoder_norm).sum(dim=1).mean()

        # L0 loss (number of active features)
        l0_loss = (outputs['z'] > 0).float().sum(dim=1).mean()

        # Explained variance A
        explained_variance_a = 1 - torch.var(x_a - outputs['x_a_recon'], dim=0) / (
            torch.var(x_a, dim=0) + 1e-8)  # Avoid division by zero

        # Explained variance B
        explained_variance_b = 1 - torch.var(x_b - outputs['x_b_recon'], dim=0) / (
            torch.var(x_b, dim=0) + 1e-8)  # Avoid division by zero

        total_loss = recon_loss + l1_coeff * l1_loss

        deads = (outputs['z'] <= 1e-2).all(dim=0)  # Identify dead neurons

        return {
            'total_loss': total_loss,
            'recon_loss': recon_loss,
            'recon_loss_a': recon_loss_a,
            'recon_loss_b': recon_loss_b,
            'l1_loss': l1_loss,
            'l0_loss': l0_loss,
            'explained_variance_a': explained_variance_a,
            'explained_variance_b': explained_variance_b,
            'deads': deads,
        }

    @property
    def decoder_vectors(self) -> Dict[str, torch.Tensor]:
        """
        Get decoder vectors (weights)
        """
        vectors = self.decoder.weight.data  # shape: [self.input_dim_a + self.input_dim_b, self.n_features]
        return {
            "model_a": vectors[:self.input_dim_a],
            "model_b": vectors[self.input_dim_a:],
        }
