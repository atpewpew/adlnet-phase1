"""
CNN + Transformer architecture.
Time-domain CNN followed by transformer encoder.
"""

import torch
import torch.nn as nn
from typing import List, Optional

from .base_model import BaseEMGModel
from ..components import CNNEncoder, TransformerEncoder, TransformerClassificationHead


class CNNTransformer(BaseEMGModel):
    """
    CNN + Transformer model.
    
    Architecture:
        Input -> CNN Encoder -> Transformer Encoder -> Classification Head -> Output
    """
    
    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        # CNN parameters
        cnn_channels: List[int] = [64, 128, 256],
        cnn_kernel_sizes: List[int] = [7, 5, 3],
        cnn_pooling_sizes: List[int] = [2, 2, 2],
        cnn_dropout: float = 0.3,
        cnn_activation: str = 'relu',
        # Transformer parameters
        transformer_d_model: int = 256,
        transformer_nhead: int = 8,
        transformer_num_layers: int = 4,
        transformer_dim_feedforward: int = 1024,
        transformer_dropout: float = 0.1,
        transformer_activation: str = 'gelu',
        use_cls_token: bool = True,
        positional_encoding_type: str = 'learnable',
        # Classifier parameters
        classifier_hidden_dims: Optional[List[int]] = None,
        classifier_dropout: float = 0.3,
        classifier_pooling: str = 'cls'
    ):
        """
        Initialize CNN + Transformer model.
        
        Args:
            n_channels: Number of input EMG channels
            n_classes: Number of output classes
            cnn_*: CNN encoder parameters
            transformer_*: Transformer encoder parameters
            use_cls_token: Whether to use CLS token
            positional_encoding_type: 'learnable' or 'sinusoidal'
            classifier_*: Classification head parameters
        """
        super().__init__(n_channels, n_classes)
        
        # Ensure transformer d_model matches CNN output channels
        assert transformer_d_model == cnn_channels[-1], \
            f"transformer_d_model ({transformer_d_model}) must match last CNN channel ({cnn_channels[-1]})"
        
        # CNN encoder
        self.cnn_encoder = CNNEncoder(
            in_channels=n_channels,
            channels=cnn_channels,
            kernel_sizes=cnn_kernel_sizes,
            pooling_sizes=cnn_pooling_sizes,
            dropout=cnn_dropout,
            activation=cnn_activation,
            batch_norm=True
        )
        
        # Transformer encoder
        self.transformer_encoder = TransformerEncoder(
            d_model=transformer_d_model,
            nhead=transformer_nhead,
            num_layers=transformer_num_layers,
            dim_feedforward=transformer_dim_feedforward,
            dropout=transformer_dropout,
            activation=transformer_activation,
            use_cls_token=use_cls_token,
            positional_encoding_type=positional_encoding_type
        )
        
        # Classification head
        self.classifier = TransformerClassificationHead(
            d_model=transformer_d_model,
            n_classes=n_classes,
            pooling=classifier_pooling,
            hidden_dims=classifier_hidden_dims,
            dropout=classifier_dropout,
            use_cls_token=use_cls_token
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch, n_channels, sequence_length)
            
        Returns:
            Logits of shape (batch, n_classes)
        """
        # CNN encoder: (batch, n_channels, seq_len) -> (batch, d_model, reduced_seq_len)
        features = self.cnn_encoder(x)
        
        # Transformer encoder: (batch, d_model, seq_len) -> (batch, d_model, seq_len+1 if CLS)
        transformed = self.transformer_encoder(features)
        
        # Classification: (batch, d_model, seq_len) -> (batch, n_classes)
        logits = self.classifier(transformed)
        
        return logits
    
    def freeze_backbone(self):
        """Freeze CNN and Transformer, keep classifier trainable."""
        for param in self.cnn_encoder.parameters():
            param.requires_grad = False
        for param in self.transformer_encoder.parameters():
            param.requires_grad = False
    
    def get_model_info(self):
        """Get model info with architecture details."""
        info = super().get_model_info()
        info.update({
            'architecture': 'CNN-Transformer',
            'has_transformer': True,
            'has_frequency_branch': False,
            'has_spatial_attention': False,
            'has_multiscale': False,
        })
        return info