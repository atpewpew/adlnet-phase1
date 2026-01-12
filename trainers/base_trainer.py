"""
Base trainer class defining the training interface.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging

logger = logging.getLogger(__name__)


class BaseTrainer(ABC):
    """
    Abstract base trainer class.
    All trainers should inherit from this and implement the required methods.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str = 'cuda',
        config: Optional[Dict] = None
    ):
        """
        Initialize base trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Optional validation data loader
            optimizer: Optimizer (if None, must be created by child class)
            device: Device to train on
            config: Configuration dictionary
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.config = config or {}
        
        # Move model to device
        self.model.to(self.device)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = None
        
        logger.info(f"Trainer initialized on device: {device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    @abstractmethod
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        pass
    
    @abstractmethod
    def validate(self) -> Dict[str, float]:
        """
        Validate the model.
        
        Returns:
            Dictionary of validation metrics
        """
        pass
    
    @abstractmethod
    def train(self, epochs: int) -> Dict[str, Any]:
        """
        Main training loop.
        
        Args:
            epochs: Number of epochs to train
            
        Returns:
            Training history and final metrics
        """
        pass
    
    def save_checkpoint(self, filepath: Path, **kwargs):
        """
        Save training checkpoint.
        
        Args:
            filepath: Path to save checkpoint
            **kwargs: Additional items to save
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'best_metric': self.best_metric,
            'config': self.config,
            **kwargs
        }
        
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: Path, strict: bool = True):
        """
        Load training checkpoint.
        
        Args:
            filepath: Path to checkpoint
            strict: Whether to strictly enforce state dict keys match
        """
        # PyTorch 2.6+ requires weights_only=False for custom objects
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        
        if self.optimizer and checkpoint.get('optimizer_state_dict'):
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_metric = checkpoint.get('best_metric')
        
        logger.info(f"Checkpoint loaded from {filepath}")
        logger.info(f"Resuming from epoch {self.current_epoch}")
        
        return checkpoint