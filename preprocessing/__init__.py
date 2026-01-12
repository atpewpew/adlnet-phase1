"""
EMG Preprocessing Package

A modular, configurable preprocessing pipeline for EMG signals,
designed for the EMAHA-DB1 dataset and extensible to other EMG datasets.

Main components:
- config: Configuration management
- signal_processing: Filtering and denoising
- normalization: Various normalization strategies
- segmentation: Windowing and phase filtering
- data_loader: Dataset loading utilities
- pipeline: Main orchestrator
"""

__version__ = "1.0.0"
__author__ = "ADLNET Research Team"

from .config import PreprocessingConfig, get_default_config, get_minimal_config, get_zcore_config
from .signal_processing import SignalProcessor
from .normalization import Normalizer
from .segmentation import Segmenter
from .data_loader import EMAHADataLoader
from .pipeline import PreprocessingPipeline

__all__ = [
    'PreprocessingConfig',
    'get_default_config',
    'get_minimal_config',
    'get_zcore_config',
    'SignalProcessor',
    'Normalizer',
    'Segmenter',
    'EMAHADataLoader',
    'PreprocessingPipeline'
]