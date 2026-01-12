"""
Simple CNN-only baseline model.
No transformer, no multi-modal processing.
"""

import torch
import torch.nn as nn
from typing import List, Optional

from .base_model import BaseEMGModel
from ..components import CNNEncoder, MLPHead


class CNNOnly(BaseEMGModel):
    """
    Simple CNN baseline.
    
    Architecture:
        Input -> CNN Encoder -> Global Pooling -> MLP Head -> Output
    """
    
    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        cnn_channels: List[int] = [64, 128, 256],
        cnn_kernel_sizes: List[int] = [7, 5, 3],
        cnn_pooling_sizes: List[int] = [2, 2, 2],
        dropout: float = 0.3,
        activation: str = 'relu',
        classifier_hidden_dims: Optional[List[int]] = None,
        pooling_type: str = 'avg'  # 'avg' or 'max'
    ):
        """
        Initialize CNN-only model.
        
        Args:
            n_channels: Number of input EMG channels
            n_classes: Number of output classes
            cnn_channels: CNN channel progression
            cnn_kernel_sizes: CNN kernel sizes
            cnn_pooling_sizes: CNN pooling sizes
            dropout: Dropout probability
            activation: Activation function
            classifier_hidden_dims: Hidden dimensions for classifier MLP
            pooling_type: Global pooling type ('avg' or 'max')
        """
        super().__init__(n_channels, n_classes)
        
        # CNN encoder
        self.encoder = CNNEncoder(
            in_channels=n_channels,
            channels=cnn_channels,
            kernel_sizes=cnn_kernel_sizes,
            pooling_sizes=cnn_pooling_sizes,
            dropout=dropout,
            activation=activation,
            batch_norm=True
        )
        
        # Global pooling
        if pooling_type == 'avg':
            self.global_pool = nn.AdaptiveAvgPool1d(1)
        elif pooling_type == 'max':
            self.global_pool = nn.AdaptiveMaxPool1d(1)
        else:
            raise ValueError(f"Unknown pooling type: {pooling_type}")
        
        # Classifier
        self.classifier = MLPHead(
            input_dim=cnn_channels[-1],
            n_classes=n_classes,
            hidden_dims=classifier_hidden_dims or [128],
            dropout=dropout
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch, n_channels, sequence_length)
            
        Returns:
            Logits of shape (batch, n_classes)
        """
        # CNN encoder: (batch, n_channels, seq_len) -> (batch, features, reduced_seq_len)
        features = self.encoder(x)
        
        # Global pooling: (batch, features, reduced_seq_len) -> (batch, features, 1)
        pooled = self.global_pool(features)
        
        # Flatten: (batch, features, 1) -> (batch, features)
        pooled = pooled.squeeze(-1)
        
        # Classifier: (batch, features) -> (batch, n_classes)
        logits = self.classifier(pooled)
        
        return logits
    
    def freeze_backbone(self):
        """Freeze CNN encoder."""
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def get_model_info(self):
        """Get model info with architecture details."""
        info = super().get_model_info()
        info.update({
            'architecture': 'CNN-Only',
            'has_transformer': False,
            'has_frequency_branch': False,
            'has_spatial_attention': False,
            'has_multiscale': False,
        })
        return info