"""
Dataset registry for easy dataset instantiation.
Allows switching datasets via configuration.
"""

from pathlib import Path
from typing import Dict, Optional
from omegaconf import DictConfig
import logging

from .emaha_dataset import EMAHADataset
from .emg_dataset import EMGDataset
from .loso_dataset import LOSODataset

logger = logging.getLogger(__name__)


class DatasetRegistry:
    """
    Central registry for all datasets.
    """
    
    _DATASETS = {
        'EMAHA-DB1': EMAHADataset,
        'EMAHA-DB4': EMAHADataset,
        'EMAHA-DB5': EMAHADataset,
        'EMAHA-DB7': EMAHADataset,
        'generic': EMGDataset,
    }
    
    @classmethod
    def register(cls, name: str, dataset_class):
        """
        Register a new dataset class.
        
        Args:
            name: Dataset identifier
            dataset_class: Dataset class (must inherit from BaseEMGDataset)
        """
        cls._DATASETS[name] = dataset_class
        logger.info(f"Registered dataset: {name}")
    
    @classmethod
    def get_dataset(
        cls,
        config: DictConfig,
        data_root: Path,
        split: str = "train"
    ):
        """
        Get dataset instance from configuration.
        
        Args:
            config: Dataset configuration (from Hydra)
            data_root: Root data directory
            split: Dataset split ('train' or 'test')
            
        Returns:
            Dataset instance
        """
        dataset_name = config.name
        split_mode = config.get('split_mode', 'trial')  # 'trial', 'loso', or 'loso_fresh'
        
        # Check if LOSO mode is requested
        if split_mode == 'loso':
            # Use LOSO dataset (undo/redo normalization approach)
            test_subject_id = config.get('test_subject_id', 25)
            
            dataset = LOSODataset(
                data_root=data_root / config.processed_path,
                split=split,
                dataset_name=f"{dataset_name}-LOSO",
                n_channels=config.n_channels,
                n_classes=config.n_classes,
                test_subject_id=test_subject_id,
                class_names=config.get('class_names', None),
                channel_names=config.get('channel_names', None),
                augmentation_config=config.get('augmentation', None),
                load_on_init=True
            )
            
            logger.info(
                f"Created LOSO dataset: {dataset_name} ({split}) - "
                f"test_subject={test_subject_id}, "
                f"{len(dataset)} samples, "
                f"{dataset.n_channels} channels, "
                f"{dataset.n_classes} classes"
            )
            
            return dataset
        
        elif split_mode == 'loso_fresh':
            # Use freshly preprocessed LOSO data (direct loading like trial-based)
            test_subject_id = config.get('test_subject_id', 25)
            
            # Build path to the LOSO-specific processed folder
            loso_path = data_root / config.processed_path
            
            # Use EMAHADataset for direct loading (data is already correctly preprocessed)
            db_name = dataset_name.split('-')[1] if '-' in dataset_name else "DB1"
            
            dataset = EMAHADataset(
                data_root=loso_path,
                split=split,
                db_name=db_name,
                class_names=config.get('class_names', None),
                channel_names=config.get('channel_names', None),
                augmentation_config=config.get('augmentation', None),
                load_on_init=True
            )
            
            logger.info(
                f"Created Fresh LOSO dataset: {dataset_name} ({split}) - "
                f"test_subject={test_subject_id}, "
                f"{len(dataset)} samples, "
                f"{dataset.n_channels} channels, "
                f"{dataset.n_classes} classes"
            )
            
            return dataset
        
        # Original trial-based split logic
        # Determine dataset class
        if dataset_name.startswith('EMAHA'):
            dataset_class = cls._DATASETS['EMAHA-DB1']
            db_name = dataset_name.split('-')[1]  # Extract "DB1" from "EMAHA-DB1"
            
            # Build dataset
            dataset = dataset_class(
                data_root=data_root / config.processed_path,
                split=split,
                db_name=db_name,
                class_names=config.get('class_names', None),
                channel_names=config.get('channel_names', None),
                augmentation_config=config.get('augmentation', None),
                load_on_init=True
            )
        else:
            # Generic EMG dataset
            dataset_class = cls._DATASETS.get(dataset_name, EMGDataset)
            
            dataset = dataset_class(
                data_root=data_root / config.get('processed_path', 'processed'),
                split=split,
                dataset_name=dataset_name,
                n_channels=config.n_channels,
                n_classes=config.n_classes,
                augmentation_config=config.get('augmentation', None),
                load_on_init=True
            )
        
        logger.info(
            f"Created dataset: {dataset_name} ({split}) - "
            f"{len(dataset)} samples, "
            f"{dataset.n_channels} channels, "
            f"{dataset.n_classes} classes"
        )
        
        return dataset


def build_dataset(config: DictConfig, split: str = "train"):
    """
    Convenience function to build dataset from config.
    
    Args:
        config: Full configuration object (must have dataset and paths)
        split: Dataset split
        
    Returns:
        Dataset instance
    """
    data_root = Path(config.paths.data_root)
    return DatasetRegistry.get_dataset(
        config=config.dataset,
        data_root=data_root,
        split=split
    )