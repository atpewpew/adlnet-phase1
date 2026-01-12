"""
Abstract base class for all EMG datasets.
Ensures consistent interface across different datasets.
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional, List
import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path


class BaseEMGDataset(Dataset, ABC):
    """
    Abstract base class for EMG datasets.
    
    All dataset implementations should inherit from this class and implement
    the required abstract methods.
    """
    
    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        transform: Optional[object] = None,
        augmentation_config: Optional[Dict] = None
    ):
        """
        Initialize base dataset.
        
        Args:
            data_root: Root directory containing processed data
            split: Dataset split ('train', 'val', or 'test')
            transform: Optional transform to apply to samples
            augmentation_config: Configuration for data augmentation
        """
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.transform = transform
        self.augmentation_config = augmentation_config or {}
        
        # These should be set by child classes
        self.data: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
        self.subject_ids: Optional[np.ndarray] = None
        self.metadata: Dict = {}
        
    @abstractmethod
    def load_data(self) -> None:
        """Load data from disk. Must be implemented by child classes."""
        pass
    
    @abstractmethod
    def get_dataset_info(self) -> Dict:
        """
        Return dataset information.
        
        Returns:
            Dictionary with dataset metadata (n_classes, n_channels, etc.)
        """
        pass
    
    def __len__(self) -> int:
        """Return the total number of samples."""
        if self.data is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (data, label, metadata)
                - data: Tensor of shape (n_channels, sequence_length)
                - label: Integer class label
                - metadata: Dictionary with additional info (subject_id, etc.)
        """
        if self.data is None:
            raise RuntimeError("Data not loaded. Call load_data() first.")
        
        # Get sample
        sample = self.data[idx]  # (n_channels, sequence_length)
        label = int(self.labels[idx])
        
        # Create metadata
        meta = {
            'index': idx,
            'subject_id': int(self.subject_ids[idx]) if self.subject_ids is not None else -1,
        }
        
        # Convert to tensor
        sample = torch.from_numpy(sample).float()
        
        # Apply transform if specified
        if self.transform is not None:
            sample = self.transform(sample)
        
        return sample, label, meta
    
    def get_class_distribution(self) -> Dict[int, int]:
        """
        Get the distribution of samples per class.
        
        Returns:
            Dictionary mapping class_id to count
        """
        unique, counts = np.unique(self.labels, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))
    
    def get_subject_distribution(self) -> Dict[int, int]:
        """
        Get the distribution of samples per subject.
        
        Returns:
            Dictionary mapping subject_id to count
        """
        if self.subject_ids is None:
            return {}
        unique, counts = np.unique(self.subject_ids, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))


class SubsetDataset(Dataset):
    """
    Wrapper to create a subset of a dataset (useful for smoke tests).
    """
    
    def __init__(self, dataset: BaseEMGDataset, indices: List[int]):
        """
        Initialize subset.
        
        Args:
            dataset: Base dataset
            indices: List of indices to include
        """
        self.dataset = dataset
        self.indices = indices
        
        # Expose dataset attributes
        self.n_channels = dataset.n_channels
        self.n_classes = dataset.n_classes
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]
    
    def get_dataset_info(self) -> Dict:
        """Get dataset info (updated for subset)."""
        info = self.dataset.get_dataset_info()
        info['n_samples'] = len(self)
        info['subset'] = True
        return info
    """
    Wrapper to create a subset of a dataset (useful for smoke tests).
    """
    
    def __init__(self, dataset: BaseEMGDataset, indices: List[int]):
        """
        Initialize subset.
        
        Args:
            dataset: Base dataset
            indices: List of indices to include
        """
        self.dataset = dataset
        self.indices = indices
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]
    
    def get_dataset_info(self) -> Dict:
        return self.dataset.get_dataset_info()