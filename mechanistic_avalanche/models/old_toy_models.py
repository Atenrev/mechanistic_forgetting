import torch
import torch.nn as nn

from dataclasses import dataclass
from torch.nn import functional as F


@dataclass
class AutoEncoderOutput:
    reconstructed_features: torch.Tensor
    hidden: torch.Tensor
    
    
@dataclass
class ClassifierOutput:
    logits: torch.Tensor
    hidden: torch.Tensor


class BaseAutoEncoderModel(nn.Module):
    """Base class for all autoencoder models"""
    
    def __init__(self, device: torch.device = torch.device("cpu")):
        super().__init__()
        self.device = device
        
    def gram(self):
        raise NotImplementedError("Subclasses must implement gram method")


class EncoderDecoderModel(BaseAutoEncoderModel):
    """Base class for encoder-decoder models with separate encoding/decoding weights"""
    
    def __init__(self,
                 in_dims: int,
                 embed_dims: int,
                 coupled: bool = True,
                 activation=None,
                 device: torch.device = torch.device("cpu")):
        super().__init__(device=device)
        self.in_dims = in_dims
        self.embed_dims = embed_dims
        self.coupled = coupled
        self.activation = activation
        
        # Encoder weights
        self.W1 = nn.Parameter(torch.empty(
            (embed_dims, in_dims), device=device))
        nn.init.xavier_normal_(self.W1)
        
        # Decoder weights (either tied to encoder or independent)
        if coupled:
            self.W2 = None  # Will use W1.T in forward
        else:
            self.W2 = nn.Parameter(torch.empty(
                (in_dims, embed_dims), device=device))
            nn.init.xavier_normal_(self.W2)
            
        self.b_final = nn.Parameter(torch.zeros((in_dims, 1), device=device))
    
    @property
    def W(self):
        """Return encoder weights (for compatibility with existing code)"""
        return self.W1
    
    def forward(self, features: torch.Tensor, return_output_only: bool = True):
        # Encode
        hidden = self.W1 @ features.T
        
        # Decode
        if self.coupled:
            reconstructed_features = self.W1.T @ hidden
        else:
            reconstructed_features = self.W2 @ hidden
            
        reconstructed_features = reconstructed_features + self.b_final
        
        # Apply activation if specified
        if self.activation is not None:
            reconstructed_features = self.activation(reconstructed_features)
            
        if return_output_only:
            return reconstructed_features.T
        
        return AutoEncoderOutput(
            reconstructed_features=reconstructed_features.T,
            hidden=hidden
        )
    
    def gram(self):
        if self.coupled:
            return self.W1.T @ self.W1
        else:
            return torch.matmul(self.W2, self.W1)


class IdentityModel(BaseAutoEncoderModel):
    """Simple single-layer model without dimensionality reduction"""
    
    def __init__(self,
                 in_dims: int,
                 activation=None,
                 device: torch.device = torch.device("cpu")):
        super().__init__(device=device)
        self.W = nn.Parameter(torch.empty(
            (in_dims, in_dims), device=device))
        nn.init.xavier_normal_(self.W)
        self.b_final = nn.Parameter(torch.zeros((in_dims, 1), device=device))
        self.activation = activation

    def forward(self, features: torch.Tensor, return_output_only: bool = True):
        reconstructed_features = self.W @ features.T
        reconstructed_features = reconstructed_features + self.b_final
        
        if self.activation is not None:
            reconstructed_features = self.activation(reconstructed_features)
            
        if return_output_only:
            return reconstructed_features.T
            
        return AutoEncoderOutput(
            reconstructed_features=reconstructed_features.T,
            hidden=reconstructed_features.T
        )
    
    def gram(self):
        return self.W


class MultiLayerModel(BaseAutoEncoderModel):
    """Model with multiple encoding/decoding layers"""

    def __init__(self,
                 in_dims: int,
                 layers: int,
                 activation=None,
                 device: torch.device = torch.device("cpu")):
        super().__init__(device=device)
        self.layers = layers
        self.in_dims = in_dims
        self.activation = activation
        self.device = device

        self.w = nn.ParameterDict()
        for i in range(layers):
            self.w[f"W{i}"] = nn.Parameter(torch.empty(
                (in_dims, in_dims), device=device))
            nn.init.xavier_normal_(self.w[f"W{i}"])
        self.b_final = nn.Parameter(torch.zeros((in_dims, 1), device=device))

    @property
    def W(self):
        W = self.w["W0"]
        for i in range(1, self.layers):
            W = self.w[f"W{i}"] @ W
        return W

    def forward(self, features: torch.Tensor, return_output_only: bool = True):
        hidden = features.T

        for i in range(self.layers):
            hidden = self.w[f"W{i}"] @ hidden
        reconstructed_features = hidden.clone()

        for i in reversed(range(self.layers)):
            reconstructed_features = self.w[f"W{i}"].T @ reconstructed_features
        reconstructed_features = reconstructed_features + self.b_final

        if self.activation is not None:
            reconstructed_features = self.activation(reconstructed_features)

        if return_output_only:
            return reconstructed_features.T

        return AutoEncoderOutput(
            reconstructed_features=reconstructed_features.T,
            hidden=hidden
        )

    def gram(self):
        return self.W.T @ self.W


class RegressionModel(nn.Module):
    """Multi-layer regression model with configurable nonlinearities
    
    Each layer has embed_dims x embed_dims dimensions, except for 
    the first (in_dims x embed_dims) and last (out_dims x embed_dims) layers.
    """
    
    def __init__(self,
                 in_dims: int,
                 out_dims: int,
                 embed_dims: int,
                 n_layers: int = 2,
                 activation=None,
                 correlations_only: bool = False,
                 strength_only: bool = False,
                 geometry_only: bool = False,
                 device: torch.device = torch.device("cpu")):
        """
        Args:
            in_dims: Input feature dimensions
            out_dims: Output dimensions
            embed_dims: Dimensions for intermediate layers
            n_layers: Number of layers (including input and output layers)
            activation: Activation function to use between layers (None for linear)
            correlations_only: If True, normalize weight columns to unit length
            strength_only: If True, enforce weight matrices to be diagonal
            geometry_only: If True, parameterize W as identity matrix multiplied by rotation matrix
            device: Device to use
        """
        super().__init__()
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.embed_dims = embed_dims
        self.n_layers = n_layers
        self.activation = activation
        self.correlations_only = correlations_only
        self.strength_only = strength_only
        self.geometry_only = geometry_only
        self.device = device
        
        # Parameter dictionary to store weights and biases
        self.ws = nn.ParameterDict()
        
        # Initialize layers
        for i in range(n_layers):
            # First layer: in_dims -> embed_dims
            if i == 0:
                self.ws[f"W{i}"] = nn.Parameter(torch.empty(
                    embed_dims, in_dims, device=device))
                self.ws[f"b{i}"] = nn.Parameter(torch.zeros(
                    embed_dims, 1, device=device))
            # Last layer: embed_dims -> out_dims
            elif i == n_layers - 1:
                self.ws[f"W{i}"] = nn.Parameter(torch.empty(
                    out_dims, embed_dims, device=device))
                self.ws[f"b{i}"] = nn.Parameter(torch.zeros(
                    out_dims, 1, device=device))
            # Middle layers: embed_dims -> embed_dims
            else:
                self.ws[f"W{i}"] = nn.Parameter(torch.empty(
                    embed_dims, embed_dims, device=device))
                self.ws[f"b{i}"] = nn.Parameter(torch.zeros(
                    embed_dims, 1, device=device))
            
            # Initialize weights
            nn.init.xavier_normal_(self.ws[f"W{i}"])
    
    def _normalize_columns(self, W):
        """Normalize each column of W to unit length"""
        if self.correlations_only:
            norm = torch.norm(W, dim=0, keepdim=True)
            # Avoid division by zero
            norm = torch.clamp(norm, min=1e-8)
            return W / norm
        return W

    def _apply_strength_only(self, W):
        """Enforce W to be a diagonal matrix"""
        if self.strength_only:
            return torch.diag(torch.diag(W))
        return W

    def _apply_geometry_only(self, W):
        """Parameterize W as a rotation matrix using a skew-symmetric matrix"""
        if self.geometry_only:
            # Create a skew-symmetric matrix from a learnable parameter
            skew_symmetric = (W - W.T) / 2
            # Compute the rotation matrix using the matrix exponential
            rotation_matrix = torch.matrix_exp(skew_symmetric)
            # Apply the rotation matrix to Identity
            W = rotation_matrix @ torch.eye(W.shape[0], device=self.device)
            return W
        return W
    
    def forward(self, features: torch.Tensor, return_output_only: bool = True):
        """Forward pass through the regression model
        
        Args:
            features: Input tensor [batch_size, in_dims]
            return_output_only: If True, return only the predictions
                               If False, return both predictions and hidden state
        
        Returns:
            If return_output_only is True: predictions [batch_size, out_dims]
            Otherwise: ClassifierOutput with predictions and hidden state
        """
        x = features.T  # [in_dims, batch_size]
        
        for i in range(self.n_layers):
            # Get normalized weights if correlations_only is True
            W_i = self._normalize_columns(self.ws[f"W{i}"])
            # Apply strength_only constraint if True
            W_i = self._apply_strength_only(W_i)
            # Apply geometry_only constraint if True
            W_i = self._apply_geometry_only(W_i)
            
            # Linear transformation
            x = W_i @ x
            x = x + self.ws[f"b{i}"]
            
            # Apply activation for all but the last layer
            if self.activation is not None and i < self.n_layers - 1:
                x = self.activation(x)
        
        if return_output_only:
            return x.T
        
        return AutoEncoderOutput(
            reconstructed_features=x.T,
            hidden=x.T
        )
    
    def gram(self):
        """Compute the Gram matrix of the model's weights"""
        W_0 = self._normalize_columns(self.ws["W0"])
        W_0 = self._apply_strength_only(W_0)
        W_0 = self._apply_geometry_only(W_0)
        W = W_0
        
        for i in range(1, self.n_layers):
            W_i = self._normalize_columns(self.ws[f"W{i}"])
            W_i = self._apply_strength_only(W_i)
            W_i = self._apply_geometry_only(W_i)
            W = W_i @ W
            
        return W.T @ W


class ToyMLPModel(nn.Module):
    """Simple MLP classifier model"""
    
    def __init__(self,
                 in_dims: int,
                 embed_dims: int,
                 out_dims: int,
                 device: torch.device = torch.device("cpu")):
        super().__init__()
        self.W = nn.Parameter(torch.empty(
            (embed_dims, in_dims), device=device))
        nn.init.xavier_normal_(self.W)
        self.b = nn.Parameter(torch.zeros((embed_dims, 1), device=device))
        
        self.head = nn.Parameter(torch.empty(
            (out_dims, embed_dims), device=device))
        nn.init.xavier_normal_(self.head)
        self.b2 = nn.Parameter(torch.zeros((out_dims, 1), device=device))

    def forward(self, features: torch.Tensor, return_output_only: bool = True):
        hidden = self.W @ features.T
        hidden_b = hidden + self.b
        hidden_relu = F.relu(hidden_b)
        
        logits = self.head @ hidden_relu
        logits = logits + self.b2
        if return_output_only:
            return logits.T
        return ClassifierOutput(
            logits=logits.T,
            hidden=hidden
        )
    
    def gram(self):
        return self.W.T @ self.W


# Legacy class definitions for backward compatibility
# These are thin wrappers around the new models
LinearAutoEncoderModel = lambda in_dims, embed_dims, device=torch.device("cpu"): EncoderDecoderModel(
    in_dims, embed_dims, coupled=True, activation=None, device=device)

LinearDecoupledAutoEncoderModel = lambda in_dims, embed_dims, device=torch.device("cpu"): EncoderDecoderModel(
    in_dims, embed_dims, coupled=False, activation=None, device=device)

MultiLinearAutoEncoderModel = lambda in_dims, layers, device=torch.device("cpu"): MultiLayerModel(
    in_dims, layers, activation=None, device=device)

IdentityAutoEncoderModel = lambda in_dims, device=torch.device("cpu"): IdentityModel(
    in_dims, activation=None, device=device)

IdentityReLUAutoEncoderModel = lambda in_dims, device=torch.device("cpu"): IdentityModel(
    in_dims, activation=F.relu, device=device)

ToyAutoEncoderModel = lambda in_dims, embed_dims, device=torch.device("cpu"): EncoderDecoderModel(
    in_dims, embed_dims, coupled=True, activation=F.relu, device=device)

ToyDecoupledAutoEncoderModel = lambda in_dims, embed_dims, device=torch.device("cpu"): EncoderDecoderModel(
    in_dims, embed_dims, coupled=False, activation=F.relu, device=device)

MultiToyAutoEncoderModel = lambda in_dims, layers, device=torch.device("cpu"): MultiLayerModel(
    in_dims, layers, activation=F.relu, device=device)

# Convenience regression model with ReLU activation
RegressionReLUModel = lambda in_dims, out_dims, embed_dims, n_layers, correlations_only=False, strength_only=False, geometry_only=False, device=torch.device("cpu"): RegressionModel(
    in_dims, out_dims, embed_dims, n_layers, activation=F.relu, correlations_only=correlations_only, strength_only=strength_only, geometry_only=geometry_only, device=device)

# Linear regression model without activations
LinearRegressionModel = lambda in_dims, out_dims, embed_dims, n_layers, correlations_only=False, strength_only=False, geometry_only=False, device=torch.device("cpu"): RegressionModel(
    in_dims, out_dims, embed_dims, n_layers, activation=None, correlations_only=correlations_only, strength_only=strength_only, geometry_only=geometry_only, device=device)


if __name__ == "__main__":
    model = ToyMLPModel(in_dims=5, embed_dims=2, out_dims=10)
    x = torch.ones(20, 5)
    print(model(x).logits.shape)


__all__ = [
    'BaseAutoEncoderModel',
    'EncoderDecoderModel',
    'IdentityModel',
    'MultiLayerModel',
    'RegressionModel',
    'AutoEncoderOutput',
    'ClassifierOutput',
    'ToyMLPModel',
    # Legacy classes for backward compatibility
    'LinearAutoEncoderModel',
    'LinearDecoupledAutoEncoderModel',
    'MultiLinearAutoEncoderModel',
    'IdentityAutoEncoderModel',
    'IdentityReLUAutoEncoderModel',
    'ToyAutoEncoderModel',
    'ToyDecoupledAutoEncoderModel',
    'MultiToyAutoEncoderModel',
    # Regression convenience wrappers
    'RegressionReLUModel',
    'LinearRegressionModel'
]