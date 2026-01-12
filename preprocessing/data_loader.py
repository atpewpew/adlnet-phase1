"""
Data loading utilities for EMAHA-DB1 dataset.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class EMAHADataLoader:
    """
    Data loader for EMAHA-DB1 dataset.
    
    Handles loading of CSV files organized as:
    raw/EMAHA-DB1/sub_<id>/activity_<label>/trial_<id>.csv
    """
    
    def __init__(self, raw_data_path: str):
        """
        Initialize data loader.
        
        Args:
            raw_data_path: Path to raw data directory
        """
        self.raw_data_path = Path(raw_data_path)
        
        if not self.raw_data_path.exists():
            raise FileNotFoundError(f"Raw data path not found: {self.raw_data_path}")
    
    def load_trial(
        self,
        subject_id: int,
        activity_id: int,
        trial_id: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a single trial CSV file.
        
        Args:
            subject_id: Subject ID (1-25)
            activity_id: Activity ID (1-21)
            trial_id: Trial ID (1-10)
            
        Returns:
            Tuple of:
            - data: EMG data, shape [n_channels, n_samples]
            - markers: Phase markers, shape [n_samples]
        """
        # Construct file path
        file_path = (
            self.raw_data_path / 
            f"sub_{subject_id}" / 
            f"activity_{activity_id}" / 
            f"trial_{trial_id}.csv"
        )
        
        if not file_path.exists():
            raise FileNotFoundError(f"Trial file not found: {file_path}")
        
        # Load CSV
        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            raise IOError(f"Error loading {file_path}: {e}")
        
        # Extract EMG channels (Chan_1 to Chan_5)
        channel_cols = ['Chan_1', 'Chan_2', 'Chan_3', 'Chan_4', 'Chan_5']
        
        if not all(col in df.columns for col in channel_cols):
            raise ValueError(f"Missing channel columns in {file_path}")
        
        emg_data = df[channel_cols].values  # Shape: [n_samples, n_channels]
        emg_data = emg_data.T  # Transpose to [n_channels, n_samples]
        
        # Extract markers
        if 'Marker' in df.columns:
            markers = df['Marker'].values  # Shape: [n_samples]
        else:
            # If no marker column, assume all action phase
            markers = np.ones(emg_data.shape[1], dtype=int)
            logger.warning(f"No Marker column in {file_path}, assuming all action phase")
        
        return emg_data, markers
    
    def get_all_trial_paths(self) -> list:
        """
        Get all trial file paths in the dataset.
        
        Returns:
            List of tuples (subject_id, activity_id, trial_id, file_path)
        """
        trials = []
        
        for subject_dir in sorted(self.raw_data_path.glob("sub_*")):
            subject_id = int(subject_dir.name.split("_")[1])
            
            for activity_dir in sorted(subject_dir.glob("activity_*")):
                activity_id = int(activity_dir.name.split("_")[1])
                
                for trial_file in sorted(activity_dir.glob("trial_*.csv")):
                    trial_id = int(trial_file.stem.split("_")[1])
                    
                    trials.append((subject_id, activity_id, trial_id, trial_file))
        
        return trials
    
    def verify_dataset_structure(self, n_subjects: int = 25, n_activities: int = 21) -> dict:
        """
        Verify dataset structure and completeness.
        
        Args:
            n_subjects: Expected number of subjects
            n_activities: Expected number of activities
            
        Returns:
            Dictionary with verification results
        """
        trials = self.get_all_trial_paths()
        
        # Group by subject and activity
        structure = {}
        for subject_id, activity_id, trial_id, file_path in trials:
            key = (subject_id, activity_id)
            if key not in structure:
                structure[key] = []
            structure[key].append(trial_id)
        
        # Check completeness
        missing = []
        for subject_id in range(1, n_subjects + 1):
            for activity_id in range(1, n_activities + 1):
                key = (subject_id, activity_id)
                if key not in structure:
                    missing.append(key)
        
        results = {
            'total_trials': len(trials),
            'total_combinations': len(structure),
            'expected_combinations': n_subjects * n_activities,
            'missing_combinations': missing,
            'is_complete': len(missing) == 0
        }
        
        return results