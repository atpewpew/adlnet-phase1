"""
Metrics for EMG classification.
Computes accuracy, F1-score, confusion matrix, etc.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    precision_score, 
    recall_score,
    confusion_matrix as sk_confusion_matrix
)
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Calculates and tracks metrics during training/evaluation.
    """
    
    def __init__(self, n_classes: int, class_names: Optional[List[str]] = None):
        """
        Initialize metrics calculator.
        
        Args:
            n_classes: Number of classes
            class_names: Optional list of class names for reporting
        """
        self.n_classes = n_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(n_classes)]
        
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics."""
        self.all_predictions = []
        self.all_targets = []
        self.all_losses = []
    
    def update(
        self, 
        predictions: torch.Tensor, 
        targets: torch.Tensor, 
        loss: Optional[float] = None
    ):
        """
        Update metrics with a batch of predictions.
        
        Args:
            predictions: Model predictions (logits or probabilities)
                        Shape: (batch_size, n_classes) or (batch_size,)
            targets: Ground truth labels, shape: (batch_size,)
            loss: Optional batch loss value
        """
        # Convert to numpy
        if predictions.dim() > 1:
            # Logits/probabilities - take argmax
            preds = predictions.argmax(dim=1).cpu().numpy()
        else:
            # Already class predictions
            preds = predictions.cpu().numpy()
        
        targets = targets.cpu().numpy()
        
        # Accumulate
        self.all_predictions.extend(preds.tolist())
        self.all_targets.extend(targets.tolist())
        
        if loss is not None:
            self.all_losses.append(loss)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics from accumulated predictions.
        
        Returns:
            Dictionary of metric names and values
        """
        if len(self.all_predictions) == 0:
            return {}
        
        preds = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        
        # Accuracy
        accuracy = accuracy_score(targets, preds)
        
        # F1 scores (macro and weighted)
        f1_macro = f1_score(targets, preds, average='macro', zero_division=0)
        f1_weighted = f1_score(targets, preds, average='weighted', zero_division=0)
        
        # Precision and Recall (macro)
        precision = precision_score(targets, preds, average='macro', zero_division=0)
        recall = recall_score(targets, preds, average='macro', zero_division=0)
        
        # Average loss
        avg_loss = np.mean(self.all_losses) if self.all_losses else 0.0
        
        metrics = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'precision': precision,
            'recall': recall,
            'loss': avg_loss,
        }
        
        return metrics
    
    def compute_per_class_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        Compute per-class precision, recall, F1.
        
        Returns:
            Dictionary mapping class names to their metrics
        """
        if len(self.all_predictions) == 0:
            return {}
        
        preds = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        
        # Per-class metrics
        precision_per_class = precision_score(
            targets, preds, average=None, zero_division=0, labels=range(self.n_classes)
        )
        recall_per_class = recall_score(
            targets, preds, average=None, zero_division=0, labels=range(self.n_classes)
        )
        f1_per_class = f1_score(
            targets, preds, average=None, zero_division=0, labels=range(self.n_classes)
        )
        
        per_class_metrics = {}
        for i in range(self.n_classes):
            class_name = self.class_names[i] if i < len(self.class_names) else f"Class_{i}"
            per_class_metrics[class_name] = {
                'precision': precision_per_class[i],
                'recall': recall_per_class[i],
                'f1': f1_per_class[i],
            }
        
        return per_class_metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """
        Compute confusion matrix.
        
        Returns:
            Confusion matrix of shape (n_classes, n_classes)
        """
        if len(self.all_predictions) == 0:
            return np.zeros((self.n_classes, self.n_classes))
        
        preds = np.array(self.all_predictions)
        targets = np.array(self.all_targets)
        
        cm = sk_confusion_matrix(
            targets, preds, labels=range(self.n_classes)
        )
        
        return cm
    
    def get_summary(self) -> str:
        """
        Get a formatted summary string of all metrics.
        
        Returns:
            Formatted string with metrics
        """
        metrics = self.compute()
        
        summary = "Metrics Summary:\n"
        summary += f"  Accuracy:    {metrics['accuracy']:.4f}\n"
        summary += f"  F1 (Macro):  {metrics['f1_macro']:.4f}\n"
        summary += f"  F1 (Weight): {metrics['f1_weighted']:.4f}\n"
        summary += f"  Precision:   {metrics['precision']:.4f}\n"
        summary += f"  Recall:      {metrics['recall']:.4f}\n"
        if metrics['loss'] > 0:
            summary += f"  Avg Loss:    {metrics['loss']:.4f}\n"
        
        return summary


class AverageMeter:
    """
    Computes and stores the average and current value.
    Useful for tracking running averages during training.
    """
    
    def __init__(self, name: str = ''):
        """
        Initialize average meter.
        
        Args:
            name: Name of the metric being tracked
        """
        self.name = name
        self.reset()
    
    def reset(self):
        """Reset all statistics."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        """
        Update with a new value.
        
        Args:
            val: New value
            n: Number of samples (for weighted average)
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0
    
    def __str__(self) -> str:
        return f"{self.name}: {self.avg:.4f} (current: {self.val:.4f})"


def test_metrics():
    """Test metrics calculator."""
    print("Testing MetricsCalculator...")
    
    # Simulate predictions
    n_classes = 5
    batch_size = 32
    
    calc = MetricsCalculator(n_classes=n_classes)
    
    # Add some batches
    for _ in range(10):
        logits = torch.randn(batch_size, n_classes)
        targets = torch.randint(0, n_classes, (batch_size,))
        loss = torch.rand(1).item()
        
        calc.update(logits, targets, loss)
    
    # Compute metrics
    metrics = calc.compute()
    print("\nOverall Metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    
    # Per-class metrics
    per_class = calc.compute_per_class_metrics()
    print("\nPer-Class Metrics (first 3 classes):")
    for i, (class_name, class_metrics) in enumerate(list(per_class.items())[:3]):
        print(f"  {class_name}:")
        for metric_name, value in class_metrics.items():
            print(f"    {metric_name}: {value:.4f}")
    
    # Confusion matrix
    cm = calc.get_confusion_matrix()
    print(f"\nConfusion Matrix Shape: {cm.shape}")
    print(f"Sum: {cm.sum()}")
    
    # Summary
    print("\n" + calc.get_summary())
    
    print("✓ MetricsCalculator test passed!\n")


if __name__ == "__main__":
    test_metrics()