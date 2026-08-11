"""
Feature-Centric Replay Plugin for Avalanche.

This plugin implements experience replay guided by feature importance computed 
through Sparse Autoencoders (SAEs). The key insight is that samples which strongly
activate important features should be prioritized for replay to protect those features
from forgetting.

Algorithm:
1. After training on task t, train an SAE to identify features
2. Compute feature importance as beta * gamma:
   - beta (feature contribution): E[y(x) * f_i(x)] - how predictive is feature i
   - gamma (probe sensitivity): w^T * phi_i - how much does the classifier rely on feature i
3. Score each training sample by how much it activates important features
4. Select top-n samples for the replay buffer
5. During training on task t+1, mix buffer samples with current batch

References:
- Paper: "A mechanistic conceptualization of forgetting" (paper_summary.tex)
- SAE utilities: crosscoder_utilities/sae.py
- Statistics computation: crosscoder_utilities/statistics.py
"""

import gc
import logging
from typing import Dict, Any, List, Optional, Tuple, Literal
from dataclasses import dataclass, field, asdict
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset, Subset
from einops import rearrange, einsum

from overcomplete.sae import train_sae

from avalanche.training.plugins import SupervisedPlugin
from avalanche.training.templates import SupervisedTemplate
from avalanche.benchmarks.utils import AvalancheDataset
from avalanche.benchmarks.utils.data_loader import ReplayDataLoader
from avalanche.training.storage_policy import ExemplarsBuffer

from mechanistic_avalanche.configs.vit_experiments import SAEConfig, get_sae_config


logger = logging.getLogger(__name__)


# ======================== Configuration ========================

@dataclass
class FeatureCentricReplayConfig:
    """Configuration for Feature-Centric Replay plugin."""
    
    # Buffer settings
    mem_size: int = 500  # Total buffer size
    buffer_mode: Literal["fixed", "growing"] = "fixed"  # fixed replaces old, growing accumulates
    
    # SAE settings
    sae_config: Optional[SAEConfig] = None  # If None, auto-configured from model
    layers: List[int] = field(default_factory=lambda: [-1])  # Layers to train SAEs on
    
    # Selection strategy
    selection_strategy: Literal["importance_weighted", "top_per_feature", "threshold"] = "importance_weighted"
    top_k_per_feature: int = 10  # For "top_per_feature" strategy
    importance_threshold: float = 0.1  # For "threshold" strategy
    
    # Buffer update settings
    rescore_old_samples: bool = False  # Re-score old samples with new SAE/importance
    
    # Debug/verbosity
    verbose: bool = True


# ======================== Custom Storage Policy ========================

class FeatureCentricBuffer(ExemplarsBuffer):
    """
    Custom buffer that stores samples selected by feature importance.
    
    This buffer doesn't do its own selection - it receives pre-selected samples
    from the FeatureCentricReplayPlugin.
    """
    
    def __init__(self, max_size: int, adaptive_size: bool = True):
        super().__init__(max_size)
        self.adaptive_size = adaptive_size
        self._num_exps = 0
    
    def post_adapt(self, agent, exp):
        """Called after training - but we handle updates externally."""
        pass
    
    def update_from_selected(
        self,
        selected_dataset: AvalancheDataset,
        num_exps: int,
    ):
        """
        Update buffer with pre-selected samples.
        
        Args:
            selected_dataset: AvalancheDataset with selected samples
            num_exps: Total number of experiences seen so far
        """
        self._num_exps = num_exps
        
        if self.adaptive_size:
            # Balanced across experiences
            samples_per_exp = self.max_size // num_exps
            
            if len(self._buffer) > 0:
                # Trim existing buffer
                existing_size = min(len(self._buffer), (num_exps - 1) * samples_per_exp)
                if existing_size > 0:
                    indices = list(range(existing_size))
                    self._buffer = self._buffer.subset(indices)
                else:
                    from avalanche.benchmarks.utils.utils import concat_datasets
                    self._buffer = concat_datasets([])
            
            # Add new samples (trimmed if needed)
            new_size = min(len(selected_dataset), samples_per_exp)
            if new_size > 0:
                new_subset = selected_dataset.subset(list(range(new_size)))
                if len(self._buffer) > 0:
                    self._buffer = self._buffer.concat(new_subset)
                else:
                    self._buffer = new_subset
        else:
            # Just append (for growing mode)
            if len(self._buffer) > 0:
                self._buffer = self._buffer.concat(selected_dataset)
            else:
                self._buffer = selected_dataset
    
    def resize(self, strategy, new_size: int):
        """Resize the buffer."""
        self.max_size = new_size
        if len(self._buffer) > self.max_size:
            self._buffer = self._buffer.subset(list(range(self.max_size)))


# ======================== Helper Functions ========================

def compute_one_hot_labels(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Convert labels to one-hot encoding with {-1, 1} values.
    
    Args:
        labels: Tensor of class labels [N]
        num_classes: Number of classes
        
    Returns:
        One-hot tensor [N, num_classes] with 1 for correct class, -1 for others
    """
    one_hot = F.one_hot(labels, num_classes=num_classes)
    one_hot = one_hot.masked_fill(one_hot == 0, -1)
    return one_hot.float()


def extract_classifier_weights(
    model: torch.nn.Module,
    task_id: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """
    Extract classifier head weights for a specific task.
    
    Args:
        model: ViT model with multi-head classifier
        task_id: Task index
        device: Device for tensor
        
    Returns:
        Classifier weight tensor [num_classes_in_task, hidden_dim] or None
    """
    if hasattr(model, 'heads'):
        # Multi-head classifier
        if task_id < len(model.heads):
            return model.heads[task_id].weight.detach().to(device)
    elif hasattr(model, 'classifier'):
        # Single-head classifier - return all weights
        return model.classifier.weight.detach().to(device)
    
    return None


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


# ======================== Main Plugin ========================

class FeatureCentricReplayPlugin(SupervisedPlugin):
    """
    Feature-Centric Replay plugin for continual learning.
    
    This plugin uses SAEs to identify important features and selects
    replay samples that strongly activate those features.
    """
    
    def __init__(
        self,
        mem_size: int = 500,
        buffer_mode: Literal["fixed", "growing"] = "fixed",
        sae_config: Optional[SAEConfig] = None,
        layers: Optional[List[int]] = None,
        selection_strategy: Literal["importance_weighted", "top_per_feature", "threshold"] = "importance_weighted",
        top_k_per_feature: int = 10,
        importance_threshold: float = 0.1,
        rescore_old_samples: bool = False,
        verbose: bool = True,
        batch_size: Optional[int] = None,
        batch_size_mem: Optional[int] = None,
        task_balanced_dataloader: bool = False,
    ):
        """
        Initialize the Feature-Centric Replay plugin.
        
        Args:
            mem_size: Total replay buffer size
            buffer_mode: "fixed" (replace old samples) or "growing" (accumulate)
            sae_config: SAE configuration (auto-configured if None)
            layers: Which layers to train SAEs on (default: [-1] for last layer)
            selection_strategy: How to select samples:
                - "importance_weighted": Score = Σ_i I_i * f_i(x)
                - "top_per_feature": Select top-k per important feature
                - "threshold": Keep samples above importance threshold
            top_k_per_feature: Samples per feature for "top_per_feature"
            importance_threshold: Threshold for "threshold" strategy
            rescore_old_samples: Whether to re-score old buffer samples with new SAE
            verbose: Print progress information
            batch_size: Batch size for current data (None = use strategy's batch size)
            batch_size_mem: Batch size for memory data (None = use strategy's batch size)
            task_balanced_dataloader: Whether to balance replay data by task
        """
        super().__init__()
        
        self.config = FeatureCentricReplayConfig(
            mem_size=mem_size,
            buffer_mode=buffer_mode,
            sae_config=sae_config,
            layers=layers if layers is not None else [-1],
            selection_strategy=selection_strategy,
            top_k_per_feature=top_k_per_feature,
            importance_threshold=importance_threshold,
            rescore_old_samples=rescore_old_samples,
            verbose=verbose,
        )
        
        # Dataloader settings (matching ReplayPlugin interface)
        self.batch_size = batch_size
        self.batch_size_mem = batch_size_mem
        self.task_balanced_dataloader = task_balanced_dataloader
        
        # Storage policy (similar to ReplayPlugin)
        self.storage_policy = FeatureCentricBuffer(
            max_size=mem_size,
            adaptive_size=(buffer_mode == "fixed"),
        )
        
        # SAE storage (one per layer, only keep the latest)
        self.saes: Dict[int, torch.nn.Module] = {}
        
        # Importance scores storage
        self.feature_importance: Dict[int, torch.Tensor] = {}
        
        # Track number of experiences seen
        self.num_exps_seen = 0
    
    def _log(self, msg: str):
        """Log message if verbose."""
        if self.config.verbose:
            logger.info(f"[FeatureCentricReplay] {msg}")
    
    def _get_sae_config(self, model: torch.nn.Module) -> SAEConfig:
        """Get or create SAE config based on model architecture."""
        if self.config.sae_config is not None:
            return self.config.sae_config
        
        # Auto-configure based on model hidden size
        hidden_size = model.hidden_dim if hasattr(model, 'hidden_dim') else 128
        return get_sae_config(hidden_size)
    
    def _extract_activations(
        self,
        model: torch.nn.Module,
        dataloader: DataLoader,
        layer: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Extract activations and collect samples from dataloader.
        
        Args:
            model: The model to extract from
            dataloader: DataLoader for input data
            layer: Which layer to extract from
            device: Device for computation
            
        Returns:
            Tuple of (activations [N*patches, hidden], samples [N, ...], labels [N], n_samples)
        """
        all_activations = []
        all_samples = []
        all_labels = []
        
        model.eval()
        with torch.no_grad():
            for batch in dataloader:
                x = batch[0].to(device)
                y = batch[1]
                
                # Get features from specified layer
                if hasattr(model, 'get_features'):
                    h = model.get_features(x, layer=layer)
                else:
                    vit_output = model.vit(x, output_hidden_states=True)
                    h = vit_output.hidden_states[layer][:, 1:]  # Exclude CLS
                
                all_activations.append(h.cpu())
                all_samples.append(x.cpu())
                all_labels.append(y.cpu() if isinstance(y, torch.Tensor) else torch.tensor(y))
        
        # Concatenate
        activations = torch.cat(all_activations, dim=0)
        samples = torch.cat(all_samples, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        # Flatten spatial dimensions for SAE
        if len(activations.shape) == 3:
            n_samples = activations.shape[0]
            activations_flat = rearrange(activations, 'n p d -> (n p) d')
        else:
            n_samples = activations.shape[0]
            activations_flat = activations
        
        return activations_flat, samples, labels, n_samples
    
    def _train_sae(
        self,
        activations: torch.Tensor,
        sae_config: SAEConfig,
        device: torch.device,
    ) -> torch.nn.Module:
        """
        Train an SAE on the given activations.
        
        Args:
            activations: Flattened activations [N*patches, hidden_dim]
            sae_config: SAE configuration
            device: Device for training
            
        Returns:
            Trained SAE model
        """
        from crosscoder_utilities.sae import create_sae
        
        # Create SAE
        sae = create_sae(sae_config, str(device))
        
        # Train SAE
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
            num_tasks=1,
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
            device=str(device),
        )
        logger.info("SAE training complete!")
            
        # Cleanup
        torch.cuda.empty_cache()
        gc.collect()
        
        sae.eval()
        return sae
    
    def _compute_codes(
        self,
        sae: torch.nn.Module,
        activations: torch.Tensor,
        n_samples: int,
        device: torch.device,
        batch_size: int = 256,
    ) -> torch.Tensor:
        """
        Compute SAE codes for activations.
        
        Args:
            sae: Trained SAE
            activations: Flattened activations [N*patches, hidden]
            n_samples: Number of original samples
            device: Device
            batch_size: Batch size for encoding
            
        Returns:
            Codes tensor [N, n_patches, n_concepts]
        """
        dataset = TensorDataset(activations)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        codes_list = []
        sae.eval()
        with torch.no_grad():
            for (batch,) in dataloader:
                _, codes = sae.encode(batch.to(device))
                codes_list.append(codes.cpu())
        
        codes_flat = torch.cat(codes_list, dim=0)
        
        # Reshape to [N, patches, concepts]
        n_patches = codes_flat.shape[0] // n_samples
        codes = rearrange(codes_flat, '(n p) c -> n p c', n=n_samples)
        
        return codes
    
    def _compute_betas(
        self,
        codes: torch.Tensor,
        labels: torch.Tensor,
        classes_in_task: List[int],
    ) -> torch.Tensor:
        """
        Compute betas (feature contribution) per class, then average absolute values.
        
        Beta_i = E[y(x) * f_i(x)] for each feature i
        
        Args:
            codes: SAE codes [N, patches, concepts]
            labels: Sample labels [N]
            classes_in_task: List of class indices in current task
            
        Returns:
            Betas tensor [n_concepts] (averaged absolute beta across classes)
        """
        # Filter to samples in this task
        mask = torch.zeros(len(labels), dtype=torch.bool)
        for c in classes_in_task:
            mask |= (labels == c)
        
        codes_task = codes[mask]
        labels_task = labels[mask]
        
        # Remap labels to 0, 1, ...
        label_map = {c: i for i, c in enumerate(sorted(classes_in_task))}
        labels_remapped = torch.tensor([label_map[int(l.item())] for l in labels_task])
        
        num_classes = len(classes_in_task)
        one_hot = compute_one_hot_labels(labels_remapped, num_classes)  # [N, C]
        
        # Average codes over patches
        codes_avg = codes_task.mean(dim=1)  # [N, concepts]
        
        # Compute beta per class: E[y_c * f_i] for each class c
        # betas shape: [concepts, classes]
        betas = einsum(
            codes_avg, one_hot,
            'n concepts, n classes -> concepts classes'
        ) / max(codes_task.shape[0], 1)
        
        # Average absolute betas across classes
        betas_avg = betas.abs().mean(dim=1)  # [concepts]
        
        return betas_avg
    
    def _compute_gammas(
        self,
        sae: torch.nn.Module,
        classifier_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute gammas (probe sensitivity) = decoder^T @ classifier_weights.
        
        Gamma_i = w^T @ phi_i where phi_i is the decoder column for feature i
        
        Args:
            sae: Trained SAE with decoder weights
            classifier_weights: Classifier head weights [num_classes, hidden_dim]
            
        Returns:
            Gammas tensor [n_concepts] (averaged absolute gamma across classes)
        """
        # Get decoder weights [n_concepts, hidden_dim]
        decoder = sae.dictionary._weights.detach()
        
        # Compute gamma: decoder @ classifier^T -> [n_concepts, num_classes]
        # classifier_weights is [num_classes, hidden_dim]
        gammas = einsum(
            decoder, classifier_weights,
            'concepts hidden, classes hidden -> concepts classes'
        )
        
        # Average absolute gammas across classes
        gammas_avg = gammas.abs().mean(dim=1)  # [concepts]
        
        return gammas_avg
    
    def _compute_importance(
        self,
        sae: torch.nn.Module,
        codes: torch.Tensor,
        labels: torch.Tensor,
        classifier_weights: torch.Tensor,
        classes_in_task: List[int],
    ) -> torch.Tensor:
        """
        Compute feature importance as beta * gamma.
        
        Args:
            sae: Trained SAE
            codes: SAE codes [N, patches, concepts]
            labels: Sample labels [N]
            classifier_weights: Classifier weights [num_classes, hidden]
            classes_in_task: Classes in current task
            
        Returns:
            Importance tensor [n_concepts]
        """
        betas = self._compute_betas(codes, labels, classes_in_task)
        gammas = self._compute_gammas(sae, classifier_weights)
        
        # Move to same device
        betas = betas.to(gammas.device)
        
        importance = betas * gammas
        return importance
    
    def _score_samples_importance_weighted(
        self,
        codes: torch.Tensor,
        importance: torch.Tensor,
    ) -> torch.Tensor:
        """
        Score samples using importance-weighted activation sum.
        
        Score(x) = Σ_i I_i * f_i(x)
        
        Args:
            codes: SAE codes [N, patches, concepts]
            importance: Feature importance [concepts]
            
        Returns:
            Scores [N]
        """
        # Average codes over patches
        codes_avg = codes.mean(dim=1)  # [N, concepts]
        
        # Weighted sum
        importance = importance.to(codes_avg.device)
        scores = (codes_avg * importance.unsqueeze(0)).sum(dim=1)  # [N]
        
        return scores
    
    def _score_samples_top_per_feature(
        self,
        codes: torch.Tensor,
        importance: torch.Tensor,
        top_k: int,
        num_top_features: int = 10,
    ) -> torch.Tensor:
        """
        Select top-k samples per important feature for diversity.
        
        Returns a score where samples selected for multiple features get higher scores.
        
        Args:
            codes: SAE codes [N, patches, concepts]
            importance: Feature importance [concepts]
            top_k: Number of samples to select per feature
            num_top_features: Number of top features to consider
            
        Returns:
            Scores [N]
        """
        codes_avg = codes.mean(dim=1)  # [N, concepts]
        importance = importance.to(codes_avg.device)
        
        # Get top features by importance
        top_feature_indices = importance.topk(min(num_top_features, len(importance))).indices
        
        # For each top feature, find samples that activate it most
        scores = torch.zeros(codes_avg.shape[0], device=codes_avg.device)
        
        for feat_idx in top_feature_indices:
            feat_activations = codes_avg[:, feat_idx]
            top_sample_indices = feat_activations.topk(min(top_k, len(feat_activations))).indices
            scores[top_sample_indices] += importance[feat_idx]
        
        return scores
    
    def _score_samples_threshold(
        self,
        codes: torch.Tensor,
        importance: torch.Tensor,
        threshold: float,
    ) -> torch.Tensor:
        """
        Score samples that activate features above importance threshold.
        
        Args:
            codes: SAE codes [N, patches, concepts]
            importance: Feature importance [concepts]
            threshold: Importance threshold
            
        Returns:
            Scores [N]
        """
        codes_avg = codes.mean(dim=1)  # [N, concepts]
        importance = importance.to(codes_avg.device)
        
        # Mask features below threshold
        mask = importance > threshold
        
        # Score is sum of activations for important features
        scores = (codes_avg * mask.unsqueeze(0).float()).sum(dim=1)
        
        return scores
    
    def _select_indices(
        self,
        scores: torch.Tensor,
        num_to_select: int,
    ) -> List[int]:
        """Select top sample indices based on scores."""
        num_to_select = min(num_to_select, len(scores))
        top_indices = scores.topk(num_to_select).indices
        return top_indices.tolist()
    
    def before_training_exp(
        self,
        strategy: SupervisedTemplate,
        num_workers: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
        **kwargs
    ):
        """
        Before training on a new experience, set up the replay dataloader.
        This follows the same pattern as Avalanche's ReplayPlugin.
        """
        if len(self.storage_policy.buffer) == 0:
            # First experience - no replay data yet
            return
        
        batch_size = self.batch_size
        if batch_size is None:
            batch_size = strategy.train_mb_size
        
        batch_size_mem = self.batch_size_mem
        if batch_size_mem is None:
            batch_size_mem = strategy.train_mb_size
        
        assert strategy.adapted_dataset is not None
        
        # Use Avalanche's ReplayDataLoader for proper task-balanced loading
        strategy.dataloader = ReplayDataLoader(
            strategy.adapted_dataset,
            self.storage_policy.buffer,
            oversample_small_tasks=True,
            batch_size=batch_size,
            batch_size_mem=batch_size_mem,
            task_balanced_dataloader=self.task_balanced_dataloader,
            num_workers=num_workers,
            shuffle=shuffle,
            drop_last=drop_last,
        )
    
    def after_training_exp(
        self,
        strategy: SupervisedTemplate,
        *args,
        **kwargs
    ):
        """
        After training on a task:
        1. Train SAE to identify features
        2. Compute feature importance
        3. Score and select samples for buffer
        """
        exp_id = strategy.experience.current_experience
        device = strategy.device
        model = strategy.model
        
        self._log(f"Processing experience {exp_id} for feature-centric replay...")
        
        # Get task-specific info
        if hasattr(strategy, 'labels_per_task') and strategy.labels_per_task:
            classes_in_task = list(strategy.labels_per_task[exp_id])
        else:
            # Fallback: assume 2 classes per task
            classes_in_task = [exp_id * 2, exp_id * 2 + 1]
        
        # Get training data
        train_dataset = strategy.experience.dataset
        train_loader = DataLoader(
            train_dataset,
            batch_size=128,
            shuffle=False,
            num_workers=0,
        )
        
        # Get SAE config
        sae_config = self._get_sae_config(model)
        
        # Process each layer
        all_scores = None
        samples = None
        labels = None
        
        for layer in self.config.layers:
            self._log(f"Processing layer {layer}...")
            
            # Extract activations
            activations, samples, labels, n_samples = self._extract_activations(
                model, train_loader, layer, device
            )
            
            self._log(f"Extracted {n_samples} samples, activations shape: {activations.shape}")
            
            # Train SAE
            self._log("Training SAE...")
            sae = self._train_sae(activations, sae_config, device)
            self.saes[layer] = sae
            
            # Compute codes
            codes = self._compute_codes(sae, activations, n_samples, device)
            self._log(f"Computed codes shape: {codes.shape}")
            
            # Get classifier weights
            classifier_weights = extract_classifier_weights(model, exp_id, device)
            if classifier_weights is None:
                self._log(f"Warning: Could not extract classifier weights for task {exp_id}")
                continue
            
            # Compute importance
            importance = self._compute_importance(
                sae, codes, labels, classifier_weights, classes_in_task
            )
            self.feature_importance[layer] = importance
            self._log(f"Computed importance, max: {importance.max():.4f}, mean: {importance.mean():.4f}")
            
            # Score samples
            if self.config.selection_strategy == "importance_weighted":
                scores = self._score_samples_importance_weighted(codes, importance)
            elif self.config.selection_strategy == "top_per_feature":
                scores = self._score_samples_top_per_feature(
                    codes, importance, self.config.top_k_per_feature
                )
            elif self.config.selection_strategy == "threshold":
                scores = self._score_samples_threshold(
                    codes, importance, self.config.importance_threshold
                )
            else:
                raise ValueError(f"Unknown selection strategy: {self.config.selection_strategy}")
            
            # Accumulate scores across layers
            if all_scores is None:
                all_scores = scores
            else:
                all_scores = all_scores + scores
        
        if all_scores is None:
            self._log("Warning: No scores computed, falling back to random selection")
            all_scores = torch.rand(len(train_dataset))
        
        # Increment experience counter
        self.num_exps_seen += 1
        
        # Select sample indices
        if self.config.buffer_mode == "fixed":
            num_to_select = self.config.mem_size // self.num_exps_seen
        else:
            num_to_select = self.config.mem_size
        
        selected_indices = self._select_indices(all_scores, num_to_select)
        
        self._log(f"Selected {len(selected_indices)} samples for buffer")
        
        # Create subset of original dataset with selected indices
        # This preserves the AvalancheDataset structure including task labels
        from avalanche.benchmarks.utils import _taskaware_classification_subset
        selected_dataset = _taskaware_classification_subset(train_dataset, indices=selected_indices)
        
        # Update buffer using the storage policy
        self.storage_policy.update_from_selected(selected_dataset, self.num_exps_seen)
        
        # Clean up
        del activations, codes
        torch.cuda.empty_cache()
        gc.collect()
        
        self._log(f"Total buffer size: {len(self.storage_policy.buffer)}")
