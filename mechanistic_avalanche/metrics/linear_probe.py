"""
Linear Probing Metric for Avalanche.

This metric trains a linear probe (classification head) on the penultimate layer
activations after each training experience, and then evaluates the accuracy of the
probe on the evaluation data.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset

from avalanche.evaluation import PluginMetric
from avalanche.evaluation.metric_results import MetricValue, MetricResult
from avalanche.evaluation.metric_utils import get_metric_name

if TYPE_CHECKING:
    from avalanche.training.templates import SupervisedTemplate


def get_backbone(model: nn.Module, last_layer_idx: int = -1):
    """
    Extracts the backbone of a model (all layers except the classification head).
    
    Args:
        model: The full model
        last_layer_idx: Index of the last layer to include in the backbone
        
    Returns:
        backbone: The model without the classification head
    """
    # For ViTClassifier/ViTClassifierSingleHead, we want everything except the head
    if hasattr(model, 'vit'):
        # Multi-head ViT classifier
        return model.vit  # type: ignore
    elif hasattr(model, 'backbone') and isinstance(model.backbone, nn.Module):
        return model.backbone
    else:
        # Fallback: treat as sequential and slice
        layers = list(model.children())
        if last_layer_idx == -1:
            last_layer_idx = len(layers) - 1
        backbone = nn.Sequential(*layers[:last_layer_idx])
        return backbone


class LinearProbe(nn.Module):
    """
    A simple linear classification head for probing.
    """
    
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class LinearProbeMetric(PluginMetric[Dict[int, float]]):
    """
    A plugin metric that trains linear probes on penultimate layer activations
    and evaluates their accuracy.
    
    After each training experience:
    1. Extract activations from the penultimate layer on the training data
    2. Train a linear probe on these activations
    
    During evaluation:
    1. Extract activations from the penultimate layer on the test data
    2. Compute accuracy using the trained probe
    """
    
    def __init__(
        self,
        probe_epochs: int = 10,
        probe_lr: float = 0.001,
        probe_batch_size: int = 128,
        verbose: bool = True,
    ):
        """
        Initialize the LinearProbeMetric.
        
        Args:
            probe_epochs: Number of epochs to train each linear probe
            probe_lr: Learning rate for probe training
            probe_batch_size: Batch size for probe training
            verbose: Whether to print training progress
        """
        super().__init__()
        self.probe_epochs = probe_epochs
        self.probe_lr = probe_lr
        self.probe_batch_size = probe_batch_size
        self.verbose = verbose
        
        # Store trained probes for each experience (with label mappings)
        self.probes: Dict[int, Dict] = {}
        
        # Store training data (activations and labels) for each experience
        # This allows us to retrain probes with updated backbone
        self.training_data: Dict[int, Dict[str, Any]] = {}
        
        # Store current evaluation results
        self.current_eval_results: Dict[int, float] = {}
        
        # Track correctness during evaluation
        self.correct_predictions = 0
        self.total_predictions = 0
        self.current_eval_exp_id = -1
    
    def reset(self) -> None:
        """Reset the metric state."""
        self.current_eval_results = {}
        self.correct_predictions = 0
        self.total_predictions = 0
        self.current_eval_exp_id = -1
    
    def result(self) -> Dict[int, float]:
        """Return the current evaluation results."""
        return self.current_eval_results
    
    def __str__(self) -> str:
        return "LinearProbeAccuracy"
    
    @torch.no_grad()
    def extract_activations(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract activations from the penultimate layer of the model.
        
        Args:
            model: The model to extract activations from
            dataloader: DataLoader containing the data
            device: Device to run on
            
        Returns:
            activations: Tensor of activations [N, hidden_dim]
            labels: Tensor of labels [N]
        """
        backbone = get_backbone(model)
        backbone.eval()  # type: ignore
        
        all_activations = []
        all_labels = []
        
        iterator = tqdm(dataloader, desc="Extracting activations") if self.verbose else dataloader
        
        for mbatch in iterator:
            inputs = mbatch[0].to(device)
            labels = mbatch[1].to(device)
            
            # Get activations from the backbone
            # For ViT models, we want the CLS token from the last hidden state
            if hasattr(model, 'vit'):
                # Real ViT model - call with output_hidden_states
                vit_output = backbone(inputs, output_hidden_states=True)  # type: ignore
                # Use CLS token (first token) from last hidden state
                acts = vit_output.hidden_states[-1][:, 0]
            elif hasattr(backbone, '__call__'):
                # Generic model - just call it
                acts = backbone(inputs)  # type: ignore
                # If output is multi-dimensional, flatten or take mean
                if len(acts.shape) > 2:
                    acts = acts.mean(dim=list(range(2, len(acts.shape))))
            else:
                raise ValueError("Cannot extract activations from this model")
            
            all_activations.append(acts.cpu())
            all_labels.append(labels.cpu())
        
        activations = torch.cat(all_activations, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        return activations, labels
    
    def train_probe(
        self,
        activations: torch.Tensor,
        labels: torch.Tensor,
        num_classes: int,
        device: torch.device
    ) -> LinearProbe:
        """
        Train a linear probe on the given activations.
        
        Args:
            activations: Training activations [N, hidden_dim]
            labels: Training labels [N]
            num_classes: Number of classes
            device: Device to train on
            
        Returns:
            probe: Trained linear probe
        """
        input_dim = activations.shape[1]
        probe = LinearProbe(input_dim, num_classes).to(device)
        
        # Create dataloader
        dataset = TensorDataset(activations, labels)
        train_loader = DataLoader(
            dataset, 
            batch_size=self.probe_batch_size, 
            shuffle=True
        )
        
        # Optimizer and loss
        optimizer = torch.optim.Adam(probe.parameters(), lr=self.probe_lr)
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        probe.train()
        iterator = range(self.probe_epochs)
        if self.verbose:
            iterator = tqdm(iterator, desc="Training linear probe")
        
        for epoch in iterator:
            total_loss = 0.0
            for batch_acts, batch_labels in train_loader:
                batch_acts = batch_acts.to(device)
                batch_labels = batch_labels.to(device)
                
                optimizer.zero_grad()
                logits = probe(batch_acts)
                loss = criterion(logits, batch_labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if self.verbose and epoch % 5 == 0:
                avg_loss = total_loss / len(train_loader)
                print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")
        
        probe.eval()
        return probe
    
    def after_training_exp(self, strategy: "SupervisedTemplate") -> None:
        """
        After training on an experience:
        1. Store the training dataset for the current experience
        2. Re-extract activations from ALL previous experiences with the updated backbone
        3. Retrain linear probes for all experiences seen so far
        
        This ensures that probes are always trained on the current backbone's representations.
        
        Args:
            strategy: The training strategy
        """
        if strategy.experience is None:
            return
        
        exp_id = strategy.experience.current_experience
        
        if self.verbose:
            print(f"\n=== Processing linear probes after experience {exp_id} ===")
        
        # Store the training dataset for this experience (for future retraining)
        current_dataset = strategy.experience.dataset
        self.training_data[exp_id] = {
            'dataset': current_dataset,
            'batch_size': strategy.train_mb_size
        }
        
        # Now retrain ALL probes (from exp 0 to current exp) with the updated backbone
        if self.verbose:
            print(f"Retraining all {exp_id + 1} probes with updated backbone...")
        
        for train_exp_id in range(exp_id + 1):
            train_data_info = self.training_data[train_exp_id]
            train_loader = DataLoader(
                train_data_info['dataset'],
                batch_size=train_data_info['batch_size'],
                shuffle=False
            )
            
            if self.verbose:
                print(f"\n  Training probe for experience {train_exp_id}...")
            
            # Extract activations with CURRENT (updated) backbone
            activations, labels = self.extract_activations(
                model=strategy.model,
                dataloader=train_loader,
                device=strategy.device
            )
            
            # Remap labels to be contiguous [0, num_classes-1]
            unique_labels = torch.unique(labels)
            num_classes = len(unique_labels)
            label_mapping = {label.item(): idx for idx, label in enumerate(unique_labels)}
            remapped_labels = torch.tensor([label_mapping[label.item()] for label in labels])
            
            if self.verbose:
                print(f"  Extracted {activations.shape[0]} activations with dimension {activations.shape[1]}")
                print(f"  Number of classes: {num_classes}")
                print(f"  Original labels: {unique_labels.tolist()}")
                print(f"  Remapped to: {list(range(num_classes))}")
            
            # Train the probe
            probe = self.train_probe(
                activations=activations,
                labels=remapped_labels,
                num_classes=num_classes,
                device=strategy.device
            )
            
            # Store the probe and label mapping
            self.probes[train_exp_id] = {
                'probe': probe.to('cpu'),  # Move to CPU to save memory
                'label_mapping': label_mapping,
                'inverse_mapping': {v: k for k, v in label_mapping.items()}
            }
            
            if self.verbose:
                print(f"  Probe for experience {train_exp_id} trained and stored.")
        
        if self.verbose:
            print(f"\n=== All {exp_id + 1} probes retrained with current backbone ===\n")
    
    def before_eval(self, strategy: "SupervisedTemplate") -> None:
        """Reset evaluation metrics before each evaluation phase."""
        self.current_eval_results = {}
    
    def before_eval_exp(self, strategy: "SupervisedTemplate") -> None:
        """Reset counters before evaluating on an experience."""
        if strategy.experience is None:
            return
        self.current_eval_exp_id = strategy.experience.current_experience
        self.correct_predictions = 0
        self.total_predictions = 0
    
    def after_eval_iteration(self, strategy: "SupervisedTemplate") -> None:
        """
        Compute accuracy after each evaluation iteration using the linear probe.
        
        Args:
            strategy: The evaluation strategy
        """
        exp_id = self.current_eval_exp_id
        
        # Check if we have a probe for this experience
        if exp_id not in self.probes:
            return
        
        # Get the probe info and move probe to device
        probe_info = self.probes[exp_id]
        probe = probe_info['probe'].to(strategy.device)
        probe.eval()
        
        # Extract activations for the current minibatch
        model = strategy.model
        backbone = get_backbone(model)
        backbone.eval()  # type: ignore
        
        with torch.no_grad():
            inputs = strategy.mb_x
            labels = strategy.mb_y
            
            # Remap labels to probe's label space
            label_mapping = probe_info['label_mapping']
            try:
                remapped_labels = torch.tensor(
                    [label_mapping[label.item()] for label in labels],
                    device=labels.device
                )
            except KeyError:
                # Labels not in this probe's training set, skip
                probe_info['probe'] = probe.to('cpu')
                return
            
            # Get activations
            if hasattr(model, 'vit'):
                # Real ViT model
                vit_output = backbone(inputs, output_hidden_states=True)  # type: ignore
                acts = vit_output.hidden_states[-1][:, 0]
            elif hasattr(backbone, '__call__'):
                # Generic model
                acts = backbone(inputs)  # type: ignore
                if len(acts.shape) > 2:
                    acts = acts.mean(dim=list(range(2, len(acts.shape))))
            else:
                raise ValueError("Cannot extract activations from this model")
            
            # Get predictions from probe
            logits = probe(acts)
            predictions = torch.argmax(logits, dim=1)
            
            # Compute accuracy
            correct = (predictions == remapped_labels).sum().item()
            total = labels.size(0)
            
            self.correct_predictions += correct
            self.total_predictions += total
        
        # Move probe back to CPU
        probe_info['probe'] = probe.to('cpu')
    
    def after_eval_exp(self, strategy: "SupervisedTemplate") -> MetricResult:
        """
        Compute and report the final accuracy for this evaluation experience.
        
        Args:
            strategy: The evaluation strategy
            
        Returns:
            Metric results
        """
        exp_id = self.current_eval_exp_id
        
        if exp_id not in self.probes or self.total_predictions == 0:
            return None
        
        # Compute accuracy
        accuracy = self.correct_predictions / self.total_predictions
        self.current_eval_results[exp_id] = accuracy
        
        return self._package_result(strategy, exp_id, accuracy)
    
    def _package_result(
        self, 
        strategy: "SupervisedTemplate",
        exp_id: int,
        accuracy: float
    ) -> MetricResult:
        """
        Package the result for logging.
        
        Args:
            strategy: The evaluation strategy
            exp_id: The experience ID
            accuracy: The computed accuracy
            
        Returns:
            Metric result
        """
        plot_x_position = strategy.clock.train_iterations
        
        metric_name = get_metric_name(
            self, 
            strategy,
            add_experience=True,
            add_task=False
        )
        
        return [
            MetricValue(
                self, 
                metric_name, 
                accuracy, 
                plot_x_position
            )
        ]


def linear_probe_metrics() -> List[PluginMetric]:
    """
    Helper method to create linear probe metrics.
    
    Returns:
        A list containing the LinearProbeMetric plugin.
    """
    return [LinearProbeMetric()]


__all__ = [
    "LinearProbeMetric",
    "LinearProbe",
    "linear_probe_metrics",
]
