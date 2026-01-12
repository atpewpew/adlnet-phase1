"""
Model components package.
Building blocks for the complete architecture.
"""

from .cnn_blocks import Conv1DBlock, CNNEncoder
from .attention import SqueezeExcitation, ChannelAttention, SpatialAttentionWrapper
from .frequency import STFTLayer, FrequencyEncoder
from .multi_scale import InceptionBlock, DilatedConvBlock, MultiScaleCNN
from .transformer import PositionalEncoding, TransformerEncoder
from .fusion import ConcatenateFusion, AttentionFusion, AdaptiveFusion
from .heads import MLPHead, TransformerClassificationHead

__all__ = [
    # CNN
    'Conv1DBlock',
    'CNNEncoder',
    # Attention
    'SqueezeExcitation',
    'ChannelAttention',
    'SpatialAttentionWrapper',
    # Frequency
    'STFTLayer',
    'FrequencyEncoder',
    # Multi-scale
    'InceptionBlock',
    'DilatedConvBlock',
    'MultiScaleCNN',
    # Transformer
    'PositionalEncoding',
    'TransformerEncoder',
    # Fusion
    'ConcatenateFusion',
    'AttentionFusion',
    'AdaptiveFusion',
    # Heads
    'MLPHead',
    'TransformerClassificationHead',
]