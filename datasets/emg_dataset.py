"""
Generic EMG dataset that loads preprocessed .npz files.
Works with any dataset following the standard format.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Optional
import logging

from .base_dataset import BaseEMGDataset
from .transforms import build_transforms

logger = logging.getLogger(__name__)


class EMGDataset(BaseEMGDataset):
    """
    Generic EMG dataset loader for preprocessed .npz files.
    
    Expected .npz format:
        - data: (N, n_channels, sequence_length)
        - labels: (N,)
        - subject_ids: (N,)
        - trial_ids: (N,) [optional]
    """
    
    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        dataset_name: str = "generic",
        n_channels: int = 8,
        n_classes: int = 10,
        augmentation_config: Optional[Dict] = None,
        load_on_init: bool = True
    ):
        """
        Initialize EMG dataset.
        
        Args:
            data_root: Path to processed data directory
            split: Dataset split ('train' or 'test')
            dataset_name: Name of the dataset
            n_channels: Number of EMG channels
            n_classes: Number of classes
            augmentation_config: Configuration for data augmentation
            load_on_init: Whether to load data immediately
        """
        # Build transform
        transform = None
        if augmentation_config is not None:
            transform = build_transforms(
                augmentation_config,
                training=(split == 'train')
            )
        
        super().__init__(
            data_root=data_root,
            split=split,
            transform=transform,
            augmentation_config=augmentation_config
        )
        
        self.dataset_name = dataset_name
        self.n_channels = n_channels
        self.n_classes = n_classes
        
        # Storage for loaded data
        self.trial_ids: Optional[np.ndarray] = None
        
        if load_on_init:
            self.load_data()
    
    def load_data(self) -> None:
        """Load preprocessed data from .npz file."""
        # Construct file path
        data_file = self.data_root / f"{self.split}.npz"
        
        if not data_file.exists():
            raise FileNotFoundError(
                f"Data file not found: {data_file}\n"
                f"Expected format: {self.data_root}/{self.split}.npz"
            )
        
        logger.info(f"Loading {self.split} data from {data_file}")
        
        # Load data
        with np.load(data_file, allow_pickle=True) as data:
            self.data = data['data']  # (N, n_channels, sequence_length)
            self.labels = data['labels']  # (N,)
            self.subject_ids = data['subject_ids']  # (N,)
            
            # Trial IDs are optional
            if 'trial_ids' in data:
                self.trial_ids = data['trial_ids']
        
        # Validate data shape
        expected_channels = self.n_channels
        actual_channels = self.data.shape[1]
        if actual_channels != expected_channels:
            logger.warning(
                f"Channel mismatch: expected {expected_channels}, "
                f"got {actual_channels}. Updating n_channels."
            )
            self.n_channels = actual_channels
        
        # Validate labels
        unique_labels = np.unique(self.labels)
        if len(unique_labels) != self.n_classes:
            logger.warning(
                f"Class count mismatch: expected {self.n_classes}, "
                f"got {len(unique_labels)} unique labels. Updating n_classes."
            )
            self.n_classes = len(unique_labels)
        
        logger.info(
            f"Loaded {len(self.data)} samples: "
            f"shape={self.data.shape}, "
            f"n_subjects={len(np.unique(self.subject_ids))}, "
            f"n_classes={self.n_classes}"
        )
        
        # Load metadata if available
        stats_file = self.data_root / "preprocessing_stats.npz"
        if stats_file.exists():
            with np.load(stats_file, allow_pickle=True) as stats:
                self.metadata = dict(stats['metadata'].item())
        
    def get_dataset_info(self) -> Dict:
        """
        Get dataset information.
        
        Returns:
            Dictionary with dataset metadata
        """
        return {
            'name': self.dataset_name,
            'n_samples': len(self),
            'n_channels': self.n_channels,
            'n_classes': self.n_classes,
            'n_subjects': len(np.unique(self.subject_ids)) if self.subject_ids is not None else 0,
            'sequence_length': self.data.shape[2] if self.data is not None else 0,
            'split': self.split,
            'class_distribution': self.get_class_distribution(),
            'subject_distribution': self.get_subject_distribution(),
        }
    
    def get_samples_by_subject(self, subject_id: int) -> np.ndarray:
        """
        Get indices of all samples from a specific subject.
        
        Args:
            subject_id: Subject ID
            
        Returns:
            Array of sample indices
        """
        if self.subject_ids is None:
            raise ValueError("Subject IDs not available")
        return np.where(self.subject_ids == subject_id)[0]
    
    def get_samples_by_class(self, class_id: int) -> np.ndarray:
        """
        Get indices of all samples from a specific class.
        
        Args:
            class_id: Class label
            
        Returns:
            Array of sample indices
        """
        return np.where(self.labels == class_id)[0]