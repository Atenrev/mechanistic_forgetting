"""Logging utilities for continual learning experiments.

This module provides a MetricsLogger class for logging metrics during
training and evaluation to CSV files.
"""

import csv
import os
from typing import Any, Callable, Dict, List, Optional


class MetricsLogger:
    """Logger for continual learning metrics.
    
    Logs metrics to a CSV file with the format:
    (metric_name, training_exp, epoch, x_plot, value)
    
    Where x_plot is a global step counter across all training.
    
    Args:
        save_dir: Directory where the CSV file will be saved
        filename: Name of the CSV file (default: metrics_all.csv)
    """
    
    def __init__(self, save_dir: str, filename: str = "metrics_all.csv"):
        self.save_dir = save_dir
        self.filename = filename
        self.filepath = os.path.join(save_dir, filename)
        self._rows: List[List[Any]] = []
        self._x_plot = 0  # Global step counter
        
        # Ensure directory exists
        os.makedirs(save_dir, exist_ok=True)
    
    def log(
        self,
        metric_name: str,
        value: float,
        training_exp: int,
        epoch: int,
        x_plot: Optional[int] = None
    ) -> None:
        """Log a single metric value.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            training_exp: Current training experience/task (1-indexed)
            epoch: Current epoch within the training experience
            x_plot: Optional custom x-axis value. If None, uses internal counter.
        """
        if x_plot is None:
            x_plot = self._x_plot
        
        self._rows.append([metric_name, training_exp, epoch, x_plot, value])
    
    def log_dict(
        self,
        metrics: Dict[str, float],
        training_exp: int,
        epoch: int,
        x_plot: Optional[int] = None
    ) -> None:
        """Log multiple metrics at once.
        
        Args:
            metrics: Dictionary mapping metric names to values
            training_exp: Current training experience/task (1-indexed)
            epoch: Current epoch within the training experience
            x_plot: Optional custom x-axis value. If None, uses internal counter.
        """
        for metric_name, value in metrics.items():
            self.log(metric_name, value, training_exp, epoch, x_plot)
    
    def step(self) -> None:
        """Increment the global step counter."""
        self._x_plot += 1
    
    def set_x_plot(self, x_plot: int) -> None:
        """Set the global step counter to a specific value."""
        self._x_plot = x_plot
    
    @property
    def x_plot(self) -> int:
        """Get the current global step counter."""
        return self._x_plot
    
    def save(self) -> None:
        """Save all logged metrics to the CSV file."""
        if not self._rows:
            return
        
        with open(self.filepath, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['metric_name', 'training_exp', 'epoch', 'x_plot', 'value'])
            writer.writerows(self._rows)
    
    def clear(self) -> None:
        """Clear all logged metrics."""
        self._rows = []
        self._x_plot = 0


class MetricComputer:
    """Registry for metric computation functions.
    
    Allows registering metric functions and computing them in batch.
    Each metric function should have the signature:
        func(**kwargs) -> float
    
    Example:
        computer = MetricComputer()
        computer.register('accuracy', lambda model, data: compute_acc(model, data))
        metrics = computer.compute_all(model=model, data=data)
    """
    
    def __init__(self):
        self._metrics: Dict[str, Callable[..., float]] = {}
    
    def register(self, name: str, func: Callable[..., float]) -> None:
        """Register a metric computation function.
        
        Args:
            name: Name of the metric
            func: Function that computes the metric value
        """
        self._metrics[name] = func
    
    def compute(self, name: str, **kwargs) -> float:
        """Compute a single metric.
        
        Args:
            name: Name of the metric to compute
            **kwargs: Arguments to pass to the metric function
            
        Returns:
            Computed metric value
        """
        if name not in self._metrics:
            raise ValueError(f"Unknown metric: {name}")
        return self._metrics[name](**kwargs)
    
    def compute_all(self, **kwargs) -> Dict[str, float]:
        """Compute all registered metrics.
        
        Args:
            **kwargs: Arguments to pass to all metric functions
            
        Returns:
            Dictionary mapping metric names to computed values
        """
        return {name: func(**kwargs) for name, func in self._metrics.items()}
    
    def compute_subset(self, names: List[str], **kwargs) -> Dict[str, float]:
        """Compute a subset of registered metrics.
        
        Args:
            names: List of metric names to compute
            **kwargs: Arguments to pass to the metric functions
            
        Returns:
            Dictionary mapping metric names to computed values
        """
        return {name: self._metrics[name](**kwargs) for name in names if name in self._metrics}
    
    @property
    def available_metrics(self) -> List[str]:
        """Get list of available metric names."""
        return list(self._metrics.keys())
