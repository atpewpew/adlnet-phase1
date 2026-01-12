"""
Dataset package initialization.
Provides easy imports and DataLoader creation utilities.
"""

from .base_dataset import BaseEMGDataset, SubsetDataset
from .emg_dataset import EMGDataset
from .emaha_dataset import EMAHADataset
from .loso_dataset import LOSODataset, clear_loso_cache
from .registry import DatasetRegistry, build_dataset
from .transforms import (
    ChannelMasking,
    GaussianNoise,
    MagnitudeScaling,
    TemporalShift,
    build_transforms
)

from torch.utils.data import DataLoader
from omegaconf import DictConfig
from typing import Tuple, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


def build_dataloaders(
    config: DictConfig,
    smoke_test: bool = False
) -> Tuple[DataLoader, DataLoader, Optional[dict]]:
    """
    Build train and test DataLoaders from configuration.
    
    Args:
        config: Full Hydra configuration
        smoke_test: If True, use only a small subset of data
        
    Returns:
        Tuple of (train_loader, test_loader, dataset_info)
    """
    # Build datasets
    train_dataset = build_dataset(config, split='train')
    test_dataset = build_dataset(config, split='test')
    
    # Smoke test: use only subset of data
    if smoke_test:
        logger.info("SMOKE TEST MODE: Using subset of data")
        
        # Select 2-3 subjects, 5 classes
        train_subjects = np.unique(train_dataset.subject_ids)[:3]
        test_subjects = np.unique(test_dataset.subject_ids)[:3]
        
        # Get indices for these subjects
        train_indices = np.isin(train_dataset.subject_ids, train_subjects)
        test_indices = np.isin(test_dataset.subject_ids, test_subjects)
        
        # Further limit to 5 classes (0-4)
        train_indices = train_indices & (train_dataset.labels < 5)
        test_indices = test_indices & (test_dataset.labels < 5)
        
        train_indices = np.where(train_indices)[0]
        test_indices = np.where(test_indices)[0]
        
        # Create subset datasets
        train_dataset = SubsetDataset(train_dataset, train_indices.tolist())
        test_dataset = SubsetDataset(test_dataset, test_indices.tolist())
        
        logger.info(
            f"Smoke test: {len(train_dataset)} train samples, "
            f"{len(test_dataset)} test samples"
        )
    
    # Get batch size from config
    batch_size = config.dataset.batch_size
    
    # Get num_workers - handle Windows issues
    num_workers = config.get('num_workers', 4)
    
    # On Windows, multiprocessing can be problematic, especially with Hydra
    # Set num_workers to 0 if issues arise
    import platform
    if platform.system() == 'Windows' and num_workers > 0:
        logger.warning(
            f"Running on Windows. If you encounter multiprocessing errors, "
            f"set num_workers=0 in config. Current: {num_workers}"
        )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=config.dataset.get('shuffle_train', True),
        num_workers=num_workers,
        pin_memory=config.get('pin_memory', True) if num_workers > 0 else False,
        drop_last=True,  # Drop last incomplete batch for stable training
        persistent_workers=num_workers > 0  # Keep workers alive between epochs
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=config.dataset.get('shuffle_test', False),
        num_workers=num_workers,
        pin_memory=config.get('pin_memory', True) if num_workers > 0 else False,
        drop_last=False,
        persistent_workers=num_workers > 0
    )
    
    # Get dataset info
    dataset_info = train_dataset.get_dataset_info() if hasattr(train_dataset, 'get_dataset_info') else train_dataset.dataset.get_dataset_info()
    
    logger.info(
        f"DataLoaders created: "
        f"{len(train_loader)} train batches, "
        f"{len(test_loader)} test batches "
        f"(num_workers={num_workers})"
    )
    
    return train_loader, test_loader, dataset_info


__all__ = [
    'BaseEMGDataset',
    'SubsetDataset',
    'EMGDataset',
    'EMAHADataset',
    'LOSODataset',
    'clear_loso_cache',
    'DatasetRegistry',
    'build_dataset',
    'build_dataloaders',
    'ChannelMasking',
    'GaussianNoise',
    'MagnitudeScaling',
    'TemporalShift',
    'build_transforms',
]