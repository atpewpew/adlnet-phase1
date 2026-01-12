"""
Evaluation script for trained models.
Loads a checkpoint and evaluates on test set.

Usage:
    python scripts/evaluate.py checkpoint=path/to/best_model.pth
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import hydra
from omegaconf import DictConfig
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import build_dataloaders
from models import build_model
from trainers import MetricsCalculator
from utils.logging import setup_logger
from utils.seed import set_seed

logger = setup_logger(__name__)


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    logger.info(f"Confusion matrix saved to: {save_path}")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def evaluate(cfg: DictConfig):
    """
    Evaluate a trained model.
    
    Args:
        cfg: Hydra configuration
    """
    logger.info("=" * 80)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 80)
    
    # Get checkpoint path from command line or config
    checkpoint_path = Path(cfg.get('checkpoint', 'experiments/best_model.pth'))
    
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        logger.error("Please specify checkpoint path:")
        logger.error("  python scripts/evaluate.py checkpoint=path/to/checkpoint.pth")
        return
    
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    
    # Set seed
    set_seed(cfg.seed)
    
    # Device
    device = cfg.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    
    # Load data (use test split)
    logger.info("\nLoading test data...")
    _, test_loader, dataset_info = build_dataloaders(cfg, smoke_test=False)
    
    logger.info(f"Test samples: {len(test_loader.dataset)}")
    logger.info(f"Test batches: {len(test_loader)}")
    
    # Build model
    logger.info("\nBuilding model...")
    model = build_model(
        config=cfg.model,
        n_channels=dataset_info['n_channels'],
        n_classes=dataset_info['n_classes'],
        input_length=dataset_info['sequence_length']
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    logger.info(f"Model loaded from epoch {checkpoint['epoch']}")
    
    # Evaluate
    logger.info("\n" + "=" * 80)
    logger.info("EVALUATING ON TEST SET")
    logger.info("=" * 80)
    
    metrics_calc = MetricsCalculator(
        n_classes=dataset_info['n_classes'],
        class_names=dataset_info.get('class_names')
    )
    
    with torch.no_grad():
        for data, labels, metadata in test_loader:
            data = data.to(device)
            labels = labels.to(device)
            
            outputs = model(data)
            metrics_calc.update(outputs, labels)
    
    # Compute metrics
    metrics = metrics_calc.compute()
    
    logger.info("\n📊 Test Set Results:")
    logger.info(f"  Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    logger.info(f"  F1 (Macro):  {metrics['f1_macro']:.4f}")
    logger.info(f"  F1 (Weight): {metrics['f1_weighted']:.4f}")
    logger.info(f"  Precision:   {metrics['precision']:.4f}")
    logger.info(f"  Recall:      {metrics['recall']:.4f}")
    
    # Per-class metrics
    per_class = metrics_calc.compute_per_class_metrics()
    
    logger.info("\n📋 Per-Class Metrics:")
    logger.info(f"{'Class':<30} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    logger.info("-" * 70)
    
    for class_name, class_metrics in per_class.items():
        logger.info(
            f"{class_name:<30} "
            f"{class_metrics['precision']:<12.4f} "
            f"{class_metrics['recall']:<12.4f} "
            f"{class_metrics['f1']:<12.4f}"
        )
    
    # Confusion matrix
    cm = metrics_calc.get_confusion_matrix()
    
    # Save results
    output_dir = checkpoint_path.parent.parent / 'evaluation'
    output_dir.mkdir(exist_ok=True)
    
    # Save confusion matrix plot
    class_names = dataset_info.get('class_names', [f"Class_{i}" for i in range(dataset_info['n_classes'])])
    plot_confusion_matrix(cm, class_names, output_dir / 'confusion_matrix.png')
    
    # Save metrics to file
    results_path = output_dir / 'test_metrics.txt'
    with open(results_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("TEST SET EVALUATION RESULTS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Epoch: {checkpoint['epoch']}\n\n")
        f.write("Overall Metrics:\n")
        for key, value in metrics.items():
            f.write(f"  {key}: {value:.4f}\n")
        f.write("\n" + metrics_calc.get_summary())
    
    logger.info(f"\nResults saved to: {output_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    evaluate()