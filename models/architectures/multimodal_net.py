"""
Complete multi-modal EMG model with all three novel techniques:
1. Multi-modal (Time + Frequency)
2. Spatial Attention
3. Multi-scale Convolutions
"""

import torch
import torch.nn as nn
from typing import List, Optional, Dict

from .base_model import BaseEMGModel
from ..components import (
    CNNEncoder, MultiScaleCNN, FrequencyEncoder,
    SpatialAttentionWrapper, AdaptiveFusion,
    TransformerEncoder, TransformerClassificationHead
)


class MultiModalEMGNet(BaseEMGModel):
    """
    Full multi-modal EMG model with all novel techniques.
    
    Architecture:
        Input
        ├─> Time-domain branch (Multi-scale CNN + Spatial Attention)
        └─> Frequency-domain branch (STFT + 2D CNN)
        ↓
        Fusion
        ↓
        Transformer Encoder
        ↓
        Classification Head
        ↓
        Output
    """
    
    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        input_length: int = 1000,
        # Feature flags (NOVEL TECHNIQUES)
        use_frequency_branch: bool = True,
        use_spatial_attention: bool = True,
        use_multiscale: bool = True,
        use_transformer: bool = True,
        # Time-domain CNN parameters
        cnn_channels: List[int] = [64, 128, 256],
        cnn_kernel_sizes: List[int] = [7, 5, 3],
        cnn_pooling_sizes: List[int] = [2, 2, 2],
        cnn_dropout: float = 0.3,
        # Multi-scale parameters (NOVEL TECHNIQUE 3)
        multiscale_type: str = 'inception',  # 'inception' or 'dilated'
        multiscale_kernel_sizes: List[int] = [3, 7, 11],
        multiscale_location: str = 'first_block',  # 'first_block' or 'all_blocks'
        # Spatial attention parameters (NOVEL TECHNIQUE 2)
        spatial_attention_type: str = 'squeeze_excitation',
        spatial_attention_reduction: int = 16,
        spatial_attention_location: str = 'all',  # 'input', 'end', or 'all'
        # Frequency branch parameters (NOVEL TECHNIQUE 1)
        freq_stft_n_fft: int = 128,
        freq_stft_hop_length: int = 32,
        freq_cnn_channels: List[int] = [64, 128, 256],
        # Fusion parameters
        fusion_type: str = 'concatenate',  # 'concatenate', 'attention', or 'add'
        # Transformer parameters
        transformer_d_model: int = 256,
        transformer_nhead: int = 8,
        transformer_num_layers: int = 4,
        transformer_dim_feedforward: int = 1024,
        transformer_dropout: float = 0.1,
        use_cls_token: bool = True,
        # Classifier parameters
        classifier_hidden_dims: Optional[List[int]] = None,
        classifier_dropout: float = 0.3
    ):
        """
        Initialize multi-modal EMG model.
        
        Args:
            n_channels: Number of input EMG channels
            n_classes: Number of output classes
            input_length: Input sequence length
            use_frequency_branch: Enable frequency-domain processing (NOVEL 1)
            use_spatial_attention: Enable spatial attention (NOVEL 2)
            use_multiscale: Enable multi-scale convolutions (NOVEL 3)
            use_transformer: Enable transformer encoder
            (other parameters documented inline)
        """
        super().__init__(n_channels, n_classes)
        
        self.use_frequency_branch = use_frequency_branch
        self.use_spatial_attention = use_spatial_attention
        self.use_multiscale = use_multiscale
        self.use_transformer = use_transformer
        
        # Calculate expected sequence length after CNN
        reduction_factor = 1
        for pool_size in cnn_pooling_sizes:
            reduction_factor *= pool_size
        target_seq_len = input_length // reduction_factor
        
        # ===================================================================
        # TIME-DOMAIN BRANCH
        # ===================================================================
        
        if use_multiscale:
            # Multi-scale CNN (NOVEL TECHNIQUE 3)
            self.time_encoder = MultiScaleCNN(
                in_channels=n_channels,
                channels=cnn_channels,
                kernel_sizes=multiscale_kernel_sizes,
                pooling_sizes=cnn_pooling_sizes,
                multi_scale_type=multiscale_type,
                dropout=cnn_dropout,
                use_first_block_only=(multiscale_location == 'first_block')
            )
        else:
            # Standard CNN
            self.time_encoder = CNNEncoder(
                in_channels=n_channels,
                channels=cnn_channels,
                kernel_sizes=cnn_kernel_sizes,
                pooling_sizes=cnn_pooling_sizes,
                dropout=cnn_dropout
            )
        
        # Spatial Attention (NOVEL TECHNIQUE 2)
        if use_spatial_attention:
            self.time_encoder = SpatialAttentionWrapper(
                cnn_encoder=self.time_encoder,
                se_reduction_ratio=spatial_attention_reduction,
                location=spatial_attention_location
            )
        
        # ===================================================================
        # FREQUENCY-DOMAIN BRANCH (NOVEL TECHNIQUE 1)
        # ===================================================================
        
        if use_frequency_branch:
            self.freq_encoder = FrequencyEncoder(
                n_channels=n_channels,
                stft_n_fft=freq_stft_n_fft,
                stft_hop_length=freq_stft_hop_length,
                cnn_channels=freq_cnn_channels,
                dropout=cnn_dropout,
                target_time_dim=target_seq_len
            )
            
            # Fusion module
            self.fusion = AdaptiveFusion(
                dim1=cnn_channels[-1],
                dim2=freq_cnn_channels[-1],
                output_dim=transformer_d_model,
                fusion_type=fusion_type
            )
        else:
            self.freq_encoder = None
            self.fusion = None
        
        # ===================================================================
        # TRANSFORMER ENCODER
        # ===================================================================
        
        if use_transformer:
            self.transformer_encoder = TransformerEncoder(
                d_model=transformer_d_model,
                nhead=transformer_nhead,
                num_layers=transformer_num_layers,
                dim_feedforward=transformer_dim_feedforward,
                dropout=transformer_dropout,
                use_cls_token=use_cls_token,
                max_seq_len=target_seq_len + 10  # +10 for safety
            )
            
            # Transformer classification head
            self.classifier = TransformerClassificationHead(
                d_model=transformer_d_model,
                n_classes=n_classes,
                pooling='cls' if use_cls_token else 'mean',
                hidden_dims=classifier_hidden_dims,
                dropout=classifier_dropout,
                use_cls_token=use_cls_token
            )
        else:
            self.transformer_encoder = None
            
            # Simple MLP classifier
            from ..components import MLPHead
            self.global_pool = nn.AdaptiveAvgPool1d(1)
            self.classifier = MLPHead(
                input_dim=transformer_d_model if use_frequency_branch else cnn_channels[-1],
                n_classes=n_classes,
                hidden_dims=classifier_hidden_dims or [128],
                dropout=classifier_dropout
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch, n_channels, sequence_length)
            
        Returns:
            Logits of shape (batch, n_classes)
        """
        # Time-domain processing
        time_features = self.time_encoder(x)
        
        # Frequency-domain processing (if enabled)
        if self.use_frequency_branch:
            freq_features = self.freq_encoder(x)
            # Fuse time and frequency features
            features = self.fusion(time_features, freq_features)
        else:
            features = time_features
        
        # Transformer encoding (if enabled)
        if self.use_transformer:
            features = self.transformer_encoder(features)
            logits = self.classifier(features)
        else:
            # Global pooling + MLP
            pooled = self.global_pool(features).squeeze(-1)
            logits = self.classifier(pooled)
        
        return logits
    
    def freeze_backbone(self):
        """Freeze all encoders, keep classifier trainable."""
        for param in self.time_encoder.parameters():
            param.requires_grad = False
        
        if self.freq_encoder is not None:
            for param in self.freq_encoder.parameters():
                param.requires_grad = False
        
        if self.transformer_encoder is not None:
            for param in self.transformer_encoder.parameters():
                param.requires_grad = False
    
    def get_model_info(self) -> Dict:
        """Get detailed model information."""
        info = super().get_model_info()
        info.update({
            'architecture': 'MultiModalEMGNet',
            'has_transformer': self.use_transformer,
            'has_frequency_branch': self.use_frequency_branch,
            'has_spatial_attention': self.use_spatial_attention,
            'has_multiscale': self.use_multiscale,
            'novel_techniques': {
                '1_multimodal': self.use_frequency_branch,
                '2_spatial_attention': self.use_spatial_attention,
                '3_multiscale': self.use_multiscale,
            }
        })
        return info