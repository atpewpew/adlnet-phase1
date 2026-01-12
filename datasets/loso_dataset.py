"""
Leave-One-Subject-Out (LOSO) dataset for EMG classification.
Combines train and test data, splits by subject, and re-normalizes properly.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import logging

from .base_dataset import BaseEMGDataset
from .transforms import build_transforms

logger = logging.getLogger(__name__)


# Global cache to avoid reloading and reprocessing data
_LOSO_CACHE: Dict[str, Dict] = {}


def _get_cache_key(data_root: Path, test_subject_id: int) -> str:
    """Generate a unique cache key for a LOSO configuration."""
    return f"{data_root}_{test_subject_id}"


def _load_and_process_loso_data(
    data_root: Path,
    test_subject_id: int
) -> Dict:
    """
    Load, combine, and process data for LOSO split.
    This function is called once and results are cached.
    
    Returns:
        Dictionary with train/test data, labels, subjects, trials, and normalization stats
    """
    cache_key = _get_cache_key(data_root, test_subject_id)
    
    # Check cache first
    if cache_key in _LOSO_CACHE:
        logger.info(f"Using cached LOSO data for test_subject={test_subject_id}")
        return _LOSO_CACHE[cache_key]
    
    logger.info(f"Loading and processing LOSO data (test_subject={test_subject_id})...")
    
    train_file = data_root / "train.npz"
    test_file = data_root / "test.npz"
    stats_file = data_root / "preprocessing_stats.npz"
    
    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"Data files not found. Expected:\n"
            f"  {train_file}\n"
            f"  {test_file}"
        )
    
    # Step 1: Load and combine all data
    logger.info(f"Loading data from {train_file} and {test_file}")
    
    with np.load(train_file, allow_pickle=True) as train_data:
        train_X = train_data['data']
        train_y = train_data['labels']
        train_subjects = train_data['subject_ids']
        train_trials = train_data.get('trial_ids', np.zeros(len(train_X), dtype=np.int64))
    
    with np.load(test_file, allow_pickle=True) as test_data:
        test_X = test_data['data']
        test_y = test_data['labels']
        test_subjects = test_data['subject_ids']
        test_trials = test_data.get('trial_ids', np.zeros(len(test_X), dtype=np.int64))
    
    # Combine
    combined_data = np.concatenate([train_X, test_X], axis=0)
    combined_labels = np.concatenate([train_y, test_y], axis=0)
    combined_subjects = np.concatenate([train_subjects, test_subjects], axis=0)
    combined_trials = np.concatenate([train_trials, test_trials], axis=0)
    
    logger.info(f"Combined data shape: {combined_data.shape}")
    
    # Step 2: Load original normalization stats
    if not stats_file.exists():
        raise FileNotFoundError(
            f"Preprocessing stats file not found: {stats_file}\n"
            "Cannot undo original normalization without these stats."
        )
    
    with np.load(stats_file, allow_pickle=True) as stats:
        orig_norm_stats = stats['normalization_stats'].item()
    
    # Step 3: Undo original normalization
    mean = orig_norm_stats['mean']
    std = orig_norm_stats['std']
    
    # Ensure correct broadcasting shape
    if mean.ndim == 3:
        pass  # Already in (1, n_channels, 1) format
    elif mean.ndim == 1:
        mean = mean.reshape(1, -1, 1)
        std = std.reshape(1, -1, 1)
    
    # Undo z-score: original = normalized * std + mean
    # Do this in-place to save memory
    combined_data = combined_data * std + mean
    
    logger.info(f"Undid normalization. Data range: [{combined_data.min():.4f}, {combined_data.max():.4f}]")
    
    # Step 4: Split by subject
    test_mask = combined_subjects == test_subject_id
    train_mask = ~test_mask
    
    train_data_split = combined_data[train_mask]
    test_data_split = combined_data[test_mask]
    
    # Free memory
    del combined_data
    
    logger.info(f"LOSO split: Train={len(train_data_split)}, Test={len(test_data_split)}")
    
    # Step 5: Re-normalize using training subjects only
    epsilon = 1e-8
    new_mean = np.mean(train_data_split, axis=(0, 2), keepdims=True)
    new_std = np.std(train_data_split, axis=(0, 2), keepdims=True)
    new_std = np.maximum(new_std, epsilon)
    
    # Apply normalization in-place
    train_data_split = (train_data_split - new_mean) / new_std
    test_data_split = (test_data_split - new_mean) / new_std
    
    logger.info(
        f"Applied LOSO normalization. "
        f"Train range: [{train_data_split.min():.4f}, {train_data_split.max():.4f}], "
        f"Test range: [{test_data_split.min():.4f}, {test_data_split.max():.4f}]"
    )
    
    # Store in cache
    result = {
        'train': {
            'data': train_data_split,
            'labels': combined_labels[train_mask],
            'subject_ids': combined_subjects[train_mask],
            'trial_ids': combined_trials[train_mask],
        },
        'test': {
            'data': test_data_split,
            'labels': combined_labels[test_mask],
            'subject_ids': combined_subjects[test_mask],
            'trial_ids': combined_trials[test_mask],
        },
        'normalization_stats': {
            'method': 'z_score',
            'mean': new_mean,
            'std': new_std,
            'epsilon': epsilon,
            'per_channel': True,
            'computed_on': 'loso_training_subjects'
        },
        'original_normalization_stats': orig_norm_stats,
    }
    
    _LOSO_CACHE[cache_key] = result
    logger.info("LOSO data cached successfully")
    
    return result


def clear_loso_cache():
    """Clear the LOSO data cache to free memory."""
    global _LOSO_CACHE
    _LOSO_CACHE.clear()
    logger.info("LOSO cache cleared")


class LOSODataset(BaseEMGDataset):
    """
    Leave-One-Subject-Out dataset loader.
    
    This dataset:
    1. Loads both train.npz and test.npz (combining all data)
    2. Undoes the original z-score normalization
    3. Splits data by subject (one subject for test, rest for train)
    4. Re-computes z-score normalization on training subjects only
    5. Applies new normalization stats to both train and test
    
    Expected .npz format:
        - data: (N, n_channels, sequence_length)
        - labels: (N,)
        - subject_ids: (N,)
        - trial_ids: (N,) [optional]
    
    Expected preprocessing_stats.npz format:
        - normalization_stats: dict with 'mean', 'std', 'method'
    """
    
    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        dataset_name: str = "EMAHA-DB1-LOSO",
        n_channels: int = 5,
        n_classes: int = 21,
        test_subject_id: int = 25,
        class_names: Optional[List[str]] = None,
        channel_names: Optional[List[str]] = None,
        augmentation_config: Optional[Dict] = None,
        load_on_init: bool = True
    ):
        """
        Initialize LOSO dataset.
        
        Args:
            data_root: Path to processed data directory
            split: Dataset split ('train' or 'test')
            dataset_name: Name of the dataset
            n_channels: Number of EMG channels
            n_classes: Number of classes
            test_subject_id: Subject ID to hold out for testing (1-25 for EMAHA-DB1)
            class_names: Optional list of class names
            channel_names: Optional list of channel names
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
        self.test_subject_id = test_subject_id
        self.class_names = class_names
        self.channel_names = channel_names
        
        # Storage for loaded data
        self.trial_ids: Optional[np.ndarray] = None
        
        # Normalization stats (will be computed for LOSO)
        self.normalization_stats: Dict = {}
        self.original_normalization_stats: Dict = {}
        
        if load_on_init:
            self.load_data()
    
    def load_data(self) -> None:
        """
        Load data with LOSO split and proper normalization.
        
        Uses cached data if available to avoid redundant processing.
        """
        logger.info(f"Loading LOSO {self.split} dataset (test_subject={self.test_subject_id})")
        
        # Get processed data (will use cache if available)
        processed = _load_and_process_loso_data(
            self.data_root,
            self.test_subject_id
        )
        
        # Get the appropriate split
        split_data = processed[self.split]
        
        self.data = split_data['data']
        self.labels = split_data['labels']
        self.subject_ids = split_data['subject_ids']
        self.trial_ids = split_data['trial_ids']
        self.normalization_stats = processed['normalization_stats']
        self.original_normalization_stats = processed['original_normalization_stats']
        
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
        if len(unique_labels) > self.n_classes:
            logger.warning(
                f"Found {len(unique_labels)} unique labels, expected {self.n_classes}. "
                "Updating n_classes."
            )
            self.n_classes = len(unique_labels)
        
        logger.info(
            f"LOSO {self.split} set loaded: "
            f"{len(self.data)} samples, shape={self.data.shape}, "
            f"n_subjects={len(np.unique(self.subject_ids))}, "
            f"n_classes={len(np.unique(self.labels))}"
        )
    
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
            'split_mode': 'loso',
            'test_subject_id': self.test_subject_id,
            'class_distribution': self.get_class_distribution(),
            'subject_distribution': self.get_subject_distribution(),
            'class_names': self.class_names,
            'channel_names': self.channel_names,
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
