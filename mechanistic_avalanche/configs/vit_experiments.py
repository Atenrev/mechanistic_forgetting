"""
Predefined experiment configurations for ViT continual learning experiments.
These configurations mirror the ones from real_models/config_experiments.py.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
from transformers import ViTConfig


# ======================== Seeds ========================

SEEDS = [42, 100, 13, 21, 4]


# ======================== Task Sequences ========================

TASK_SEQUENCES = {
    0: [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],  # Sequential
    1: [[5, 9], [3, 1], [7, 2], [6, 4], [0, 8]],  # Sequence 1 (used in paper)
    2: [[3, 5], [1, 9], [2, 0], [4, 7], [6, 8]],  # Sequence 2
}


# ======================== Crosscoder Configurations ========================

@dataclass
class SAEConfig:
    """
    Configuration for Sparse Autoencoder training.
    
    Default values match the paper's CIFAR10_5tasks experiment.
    """
    architecture: str = 'TopKSAE'  # TopKSAE, BatchTopKSAE, or JumpSAE
    input_dim: int = 128  # Per-task hidden dimension (will be multiplied by num_tasks)
    nb_concepts: int = 192  # Number of SAE concepts (typically input_dim * sae_dim_multiplier)
    sparse_factor: int = 6  # Top-k sparsity
    batch_size: int = 256
    epochs: int = 3
    lr: float = 5e-4
    max_l1_coeff: float = 0.001
    sae_dim_multiplier: float = 1.5  # Multiplier for nb_concepts
    layer_hidden_states: int = -1  # Which layer to extract activations from


# ======================== Model Configurations ========================

@dataclass
class ViTModelConfig:
    """Configuration for ViT model architecture."""
    image_size: int = 224
    num_channels: int = 3
    patch_size: int = 16
    hidden_size: int = 128
    num_hidden_layers: int = 6
    num_attention_heads: int = 4
    intermediate_size: int = 256

    def to_vit_config(self) -> ViTConfig:
        """Convert to HuggingFace ViTConfig."""
        return ViTConfig(
            image_size=self.image_size,
            num_channels=self.num_channels,
            patch_size=self.patch_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
        )


# Dataset-specific model configurations (matching real_models/config_experiments.py)
CIFAR10_MODEL_CONFIG = ViTModelConfig(
    image_size=224,
    num_channels=3,
    patch_size=4,
    hidden_size=128,
    num_hidden_layers=6,
    num_attention_heads=4,
    intermediate_size=256,
)

CIFAR100_MODEL_CONFIG = ViTModelConfig(
    image_size=224,
    num_channels=3,
    patch_size=4,
    hidden_size=384,
    num_hidden_layers=12,
    num_attention_heads=6,
    intermediate_size=1536,
)

MNIST_MODEL_CONFIG = ViTModelConfig(
    image_size=224,
    num_channels=3,  # MNIST converted to 3 channels
    patch_size=4,
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=128,
)

FASHION_MNIST_MODEL_CONFIG = ViTModelConfig(
    image_size=224,
    num_channels=3,
    patch_size=4,
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=128,
)


# ======================== Training Configurations ========================

@dataclass
class TrainingConfig:
    """Configuration for training.
    
    Matches the training configs from real_models/config_experiments.py.
    """
    batch_size: int = 128
    epochs: int = 100
    lr: float = 2e-3
    lr_ft: float = 1e-4  # Learning rate for fine-tuning on subsequent tasks
    weight_decay: float = 0.0
    use_cosine_scheduler: bool = True


# Dataset-specific training configs (matching real_models/config_experiments.py)
CIFAR10_TRAIN_CONFIG = TrainingConfig(
    batch_size=128,
    epochs=100,
    lr=2e-3,
    lr_ft=1e-4,
    weight_decay=0.0,
)

CIFAR100_TRAIN_CONFIG = TrainingConfig(
    batch_size=128,
    epochs=100,
    lr=2e-3,
    lr_ft=1e-4,
    weight_decay=0.0,
)

MNIST_TRAIN_CONFIG = TrainingConfig(
    batch_size=128,
    epochs=20,
    lr=2e-3,
    lr_ft=1e-4,
    weight_decay=0.0,
)

FASHION_MNIST_TRAIN_CONFIG = TrainingConfig(
    batch_size=128,
    epochs=50,
    lr=2e-3,
    lr_ft=1e-4,
    weight_decay=0.0,
)


# ======================== SAE Configurations ========================

def get_sae_config(
    hidden_size: int, 
    architecture: str = 'TopKSAE',
    sparse_factor: int = 6,
    sae_dim_multiplier: float = 1.5,
    layer_hidden_states: int = -1,
) -> SAEConfig:
    """
    Get SAE configuration matching the paper's experiments.
    
    Default values match the main configuration:
    - architecture=TopKSAE
    - sparse_factor=6
    - sae_dim_multiplier=1.5
    """
    return SAEConfig(
        architecture=architecture,
        input_dim=hidden_size,
        nb_concepts=int(hidden_size * sae_dim_multiplier),
        sparse_factor=sparse_factor,
        sae_dim_multiplier=sae_dim_multiplier,
        batch_size=256,
        epochs=3,
        lr=5e-4,
        max_l1_coeff=0.001,
        layer_hidden_states=layer_hidden_states,
    )


# ======================== Experiment Configurations ========================

@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    # Experiment identity
    experiment_name: str = "default"
    
    # Dataset settings
    dataset: str = "CIFAR10"
    n_tasks: int = 5
    classes_per_task: int = 2
    task_sequence: int = 1  # Default to sequence 1 (used in paper)
    
    # Model settings
    model_config: ViTModelConfig = field(default_factory=lambda: CIFAR10_MODEL_CONFIG)
    task_incremental: bool = True
    
    # Training settings
    training_config: TrainingConfig = field(default_factory=lambda: CIFAR10_TRAIN_CONFIG)
    
    # CL method settings
    plugins: List[str] = field(default_factory=list)
    ewc_lambda: float = 1.0
    si_lambda: float = 1.0
    lwf_alpha: float = 1.0
    replay_size: int = 500
    
    # SAE/Crosscoder settings
    use_crosscoder: bool = True
    sae_config: Optional[SAEConfig] = None
    layer_hidden_states: int = -1
    
    # Experiment settings
    checkpoints_dir: str = "checkpoints"
    experiment_dir: str = "results/vit_avalanche"
    use_wandb: bool = False
    wandb_project: str = "vit_continual_learning"
    debug: bool = False


# ======================== Predefined Experiments ========================

# Main experiment from the paper: CIFAR10_5tasks with TopKSAE, sparse_factor=6, task_sequence=1
CIFAR10_5TASKS_CONFIG = ExperimentConfig(
    experiment_name="CIFAR10_5tasks",
    dataset="CIFAR10",
    n_tasks=5,
    classes_per_task=2,
    task_sequence=1,  # Paper uses sequence 1
    model_config=CIFAR10_MODEL_CONFIG,
    training_config=CIFAR10_TRAIN_CONFIG,
    # task_incremental=True,
    task_incremental=False,
    use_crosscoder=True,
    sae_config=get_sae_config(
        CIFAR10_MODEL_CONFIG.hidden_size,
        architecture='TopKSAE',
        sparse_factor=6,
        sae_dim_multiplier=1.5,
    ),
)

MNIST_5TASKS_CONFIG = ExperimentConfig(
    experiment_name="MNIST_5tasks",
    dataset="MNIST",
    n_tasks=5,
    classes_per_task=2,
    task_sequence=1,
    model_config=MNIST_MODEL_CONFIG,
    training_config=MNIST_TRAIN_CONFIG,
    task_incremental=True,
    use_crosscoder=True,
    sae_config=get_sae_config(
        MNIST_MODEL_CONFIG.hidden_size,
        architecture='TopKSAE',
        sparse_factor=6,
        sae_dim_multiplier=1.5,
    ),
)

FASHION_MNIST_5TASKS_CONFIG = ExperimentConfig(
    experiment_name="FASHION_MNIST_5tasks",
    dataset="FASHION_MNIST",
    n_tasks=5,
    classes_per_task=2,
    task_sequence=1,
    model_config=FASHION_MNIST_MODEL_CONFIG,
    training_config=FASHION_MNIST_TRAIN_CONFIG,
    task_incremental=True,
    use_crosscoder=True,
    sae_config=get_sae_config(
        FASHION_MNIST_MODEL_CONFIG.hidden_size,
        architecture='TopKSAE',
        sparse_factor=6,
        sae_dim_multiplier=1.5,
    ),
)


# Registry of all experiments
EXPERIMENT_REGISTRY: Dict[str, ExperimentConfig] = {
    "CIFAR10_5tasks": CIFAR10_5TASKS_CONFIG,
    "MNIST_5tasks": MNIST_5TASKS_CONFIG,
    "FASHION_MNIST_5tasks": FASHION_MNIST_5TASKS_CONFIG,
}


def get_experiment_config(name: str) -> ExperimentConfig:
    """Get a predefined experiment configuration by name."""
    if name not in EXPERIMENT_REGISTRY:
        available = list(EXPERIMENT_REGISTRY.keys())
        raise ValueError(f"Unknown experiment: {name}. Available: {available}")
    return EXPERIMENT_REGISTRY[name]


def list_experiments() -> List[str]:
    """List all available experiment names."""
    return list(EXPERIMENT_REGISTRY.keys())
