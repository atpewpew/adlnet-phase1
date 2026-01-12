"""
Complete model architectures.
"""

from .base_model import BaseEMGModel
from .cnn_only import CNNOnly
from .cnn_transformer import CNNTransformer
from .multimodal_net import MultiModalEMGNet

__all__ = [
    'BaseEMGModel',
    'CNNOnly',
    'CNNTransformer',
    'MultiModalEMGNet',
]