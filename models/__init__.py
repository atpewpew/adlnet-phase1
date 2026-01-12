"""
Models package.
"""

from .architectures import BaseEMGModel, CNNOnly, CNNTransformer, MultiModalEMGNet
from .factory import build_model

__all__ = [
    'BaseEMGModel',
    'CNNOnly',
    'CNNTransformer',
    'MultiModalEMGNet',
    'build_model',
]