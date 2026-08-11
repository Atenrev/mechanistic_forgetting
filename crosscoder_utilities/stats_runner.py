"""
Statistics runner for crosscoder analysis.

Orchestrates loading SAE checkpoints and computing statistics,
separate from training concerns.
"""

import gc
import json
import logging
import os
from typing import Dict, Any, List, Optional

import torch
from torch.utils.data import DataLoader

from mechanistic_avalanche.configs.vit_experiments import SAEConfig

from .activations import ActivationExtractor
from .sae import create_sae, compute_codes
from .statistics import StatisticsComputer


logger = logging.getLogger(__name__)


class StatisticsRunner:
    """
    Runs statistics computation on a trained SAE.
    
    Handles:
    - Loading SAE checkpoints
    - Extracting test activations
    - Computing codes
    - Computing and saving statistics (importance, betas, variances)
    """
    
    def __init__(
        self,
        save_dir: str,
        model_checkpoints: Dict[int, Dict[str, Any]],
        activation_extractor: ActivationExtractor,
        labels_per_task: List[List[int]],
        sae_config: SAEConfig,
        test_loader: DataLoader,
        image_size: int = 32,
        patch_size: int = 4,
        device: str = "cuda",
    ):
        """
        Initialize the statistics runner.
        
        Args:
            save_dir: Directory containing SAE checkpoint
            model_checkpoints: Dictionary of loaded model checkpoints
            model_config: ViT model configuration
            num_classes_per_head: Number of classes per classification head
            labels_per_task: List of class labels for each task
            sae_config: SAE configuration
            test_loader: DataLoader for test set
            image_size: Image size for reshaping codes
            patch_size: Patch size for reshaping codes
            device: Device for computation
        """
        self.save_dir = save_dir
        self.model_checkpoints = model_checkpoints
        self.labels_per_task = labels_per_task
        self.sae_config = sae_config
        self.test_loader = test_loader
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
    
    def run(self) -> bool:
        """
        Load SAE and compute statistics.
        
        Returns:
            True if successful, False otherwise
        """
        # Load SAE
        sae = self._load_sae()
        if sae is None:
            return False
        
        # Extract test activations
        logger.info("Extracting test activations...")
        test_activations = self.activation_extractor.extract_stacked_activations(
            checkpoints=self.model_checkpoints,
            data_loader=self.test_loader,
            layer=self.sae_config.layer_hidden_states,
        )
        
        if test_activations is None:
            logger.error("Failed to extract test activations.")
            return False
        
        # Compute codes
        logger.info("Computing SAE codes...")
        codes = compute_codes(
            sae=sae,
            activations=test_activations,
            image_size=self.image_size,
            patch_size=self.patch_size,
            device=self.device,
        )
        
        # Compute statistics
        logger.info("Computing statistics...")
        inferred_d_model = test_activations.shape[-1] // self.num_tasks
        
        stats_computer = StatisticsComputer(
            checkpoints=self.model_checkpoints,
            labels_per_task=self.labels_per_task,
            device=self.device,
        )
        
        importance, betas, variances = stats_computer.compute_all(
            sae=sae,
            codes=codes,
            test_loader=self.test_loader,
            input_dim=inferred_d_model,
            num_tasks=self.num_tasks,
        )
        
        # Save statistics
        self._save_statistics(importance, betas, variances)
        
        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()
        
        logger.info("Statistics computation complete!")
        return True
    
    def _load_sae(self) -> Optional[torch.nn.Module]:
        """Load SAE from checkpoint."""
        if not os.path.exists(self.checkpoint_path):
            logger.error(f"SAE checkpoint not found: {self.checkpoint_path}")
            logger.error("Run training first or check checkpoint path.")
            return None
        
        logger.info(f"Loading SAE checkpoint from {self.checkpoint_path}...")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        
        # Update SAE config from checkpoint if available
        if 'sae_config' in checkpoint:
            saved_config = checkpoint['sae_config']
            self.sae_config.input_dim = saved_config.get('input_dim', self.sae_config.input_dim)
            self.sae_config.nb_concepts = saved_config.get('nb_concepts', self.sae_config.nb_concepts)
        
        # Create and load SAE model
        sae = create_sae(self.sae_config, self.device)
        sae.load_state_dict(checkpoint['model_state_dict'])
        sae.eval()
        
        logger.info(f"SAE loaded: {self.sae_config.architecture} with {self.sae_config.nb_concepts} concepts")
        return sae
    
    def _save_statistics(
        self,
        importance: Dict,
        betas: Dict,
        variances: Dict,
    ) -> None:
        """Save statistics to JSON files."""
        base_path = self.checkpoint_path[:-3]  # Remove .pt extension
        
        self._save_json(f"{base_path}_importance.json", importance)
        self._save_json(f"{base_path}_betas.json", betas)
        self._save_json(f"{base_path}_variances.json", variances)
        
        logger.info("Statistics saved.")
    
    def _save_json(self, path: str, data: Dict) -> None:
        """Save dictionary to JSON file."""
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved: {path}")
