"""
Crosscoder/SAE trainer.

Handles the training pipeline: activation extraction and SAE training.
Statistics computation is handled separately by StatisticsRunner.
"""

import gc
import logging
import os
from typing import Dict, Any, List, Optional

import torch
from torch.utils.data import DataLoader

from mechanistic_avalanche.configs.vit_experiments import SAEConfig

from .activations import ActivationExtractor
from .sae import create_sae, train_sae_model, save_sae_checkpoint


logger = logging.getLogger(__name__)


class CrosscoderTrainer:
    """
    Trains a crosscoder/SAE on model activations.
    
    Pipeline:
    1. Extract activations from all task checkpoints
    2. Stack activations across tasks
    3. Train SAE on stacked activations
    4. Save checkpoint
    """
    
    def __init__(
        self,
        save_dir: str,
        model_checkpoints: Dict[int, Dict[str, Any]],
        activation_extractor: ActivationExtractor,
        sae_config: SAEConfig,
        train_loader: DataLoader,
        image_size: int = 32,
        patch_size: int = 4,
        device: str = "cuda",
    ):
        """
        Initialize the crosscoder trainer.
        
        Args:
            save_dir: Directory to save outputs
            model_checkpoints: Dictionary of loaded model checkpoints
            activation_extractor: Activation extractor instance
            sae_config: SAE configuration
            train_loader: DataLoader for training set
            image_size: Image size for reshaping codes
            patch_size: Patch size for reshaping codes
            device: Device for training
        """
        self.save_dir = save_dir
        self.model_checkpoints = model_checkpoints
        self.sae_config = sae_config
        self.train_loader = train_loader
        self.image_size = image_size
        self.patch_size = patch_size
        self.device = device
        self.activation_extractor = activation_extractor
    
    @property
    def num_tasks(self) -> int:
        """Number of tasks (excluding initial checkpoint)."""
        return len([k for k in self.model_checkpoints.keys() if k > 0]) or 1
    
    @property
    def checkpoint_path(self) -> str:
        """Path to SAE checkpoint file."""
        return os.path.join(
            self.save_dir,
            f"{self.sae_config.architecture}_{self.sae_config.sparse_factor}_{self.sae_config.layer_hidden_states}.pt"
        )
    
    def train(self) -> bool:
        """
        Run the training pipeline.
        
        Returns:
            True if training was successful, False otherwise
        """
        try:
            from overcomplete.sae import TopKSAE
        except ImportError:
            logger.error("overcomplete package not found. Please install it.")
            return False
        
        if len(self.model_checkpoints) == 0:
            logger.error("No model checkpoints available.")
            return False
        
        # Step 1: Extract stacked activations
        logger.info(f"Extracting activations from {self.num_tasks} task checkpoints...")
        activations = self._extract_activations()
        
        if activations is None:
            logger.error("Failed to extract activations.")
            return False
        
        logger.info(f"Stacked activations shape: {activations.shape}")
        
        # Step 2: Update SAE config based on activations
        self._update_sae_config(activations)
        
        # Step 3: Create and train SAE
        logger.info("Creating SAE model...")
        sae = create_sae(self.sae_config, self.device)
        
        logs = train_sae_model(
            sae=sae,
            activations=activations,
            sae_config=self.sae_config,
            num_tasks=self.num_tasks,
            device=self.device,
        )
        
        # Step 4: Save SAE checkpoint
        save_sae_checkpoint(sae, self.sae_config, logs, self.checkpoint_path)
        
        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()
        
        logger.info("Crosscoder training complete!")
        return True
    
    def _extract_activations(self) -> Optional[torch.Tensor]:
        """Extract stacked activations from all checkpoints."""
        return self.activation_extractor.extract_stacked_activations(
            checkpoints=self.model_checkpoints,
            data_loader=self.train_loader,
            layer=self.sae_config.layer_hidden_states,
        )
    
    def _update_sae_config(self, activations: torch.Tensor) -> None:
        """Update SAE config based on actual activation dimensions."""
        inferred_d_model = activations.shape[-1] // self.num_tasks
        
        self.sae_config.input_dim = self.num_tasks * inferred_d_model
        self.sae_config.nb_concepts = int(inferred_d_model * self.sae_config.sae_dim_multiplier)
        
        logger.info(f"Input dimension: {self.sae_config.input_dim}")
        logger.info(f"Number of concepts: {self.sae_config.nb_concepts}")
