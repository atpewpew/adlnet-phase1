"""
Checkpoint saving and loading utilities.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import torch
import logging

logger = logging.getLogger(__name__)


def save_checkpoint(
    state: Dict[str, Any],
    filepath: Path,
    is_best: bool = False
):
    """
    Save a checkpoint.
    
    Args:
        state: Dictionary containing model state, optimizer state, etc.
        filepath: Path to save checkpoint
        is_best: Whether this is the best model so far
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, filepath)
    logger.info(f"Checkpoint saved to {filepath}")
    
    if is_best:
        best_path = filepath.parent / "best_model.pth"
        torch.save(state, best_path)
        logger.info(f"Best model saved to {best_path}")


def load_checkpoint(
    filepath: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Load a checkpoint.
    
    Args:
        filepath: Path to checkpoint file
        model: Model to load state into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        device: Device to load tensors to
        
    Returns:
        Dictionary with loaded metadata (epoch, metrics, etc.)
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    # PyTorch 2.6+ requires weights_only=False for custom objects
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"Model state loaded from {filepath}")
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info("Optimizer state loaded")
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logger.info("Scheduler state loaded")
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'best_metric': checkpoint.get('best_metric', None),
        'config': checkpoint.get('config', None)
    }
    