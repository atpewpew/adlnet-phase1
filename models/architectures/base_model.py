"""
Abstract base model class.
Defines the interface all models must follow.
"""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Dict, Any


class BaseEMGModel(nn.Module, ABC):
    """
    Abstract base class for all EMG models.
    Ensures consistent interface across different architectures.
    """
    
    def __init__(self, n_channels: int, n_classes: int):
        """
        Initialize base model.
        
        Args:
            n_channels: Number of input EMG channels
            n_classes: Number of output classes
        """
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, n_channels, sequence_length)
            
        Returns:
            Class logits of shape (batch, n_classes)
        """
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Dictionary with model metadata
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': self.__class__.__name__,
            'n_channels': self.n_channels,
            'n_classes': self.n_classes,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
        }
    
    def freeze_backbone(self):
        """Freeze all parameters except the classification head."""
        # This should be overridden by child classes that have a clear backbone/head split
        raise NotImplementedError("freeze_backbone must be implemented by child class")
    
    def unfreeze_all(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True