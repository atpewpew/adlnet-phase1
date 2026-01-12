"""
Main preprocessing pipeline orchestrator for EMAHA-DB1.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import logging
from tqdm import tqdm

from .config import PreprocessingConfig
from .data_loader import EMAHADataLoader
from .signal_processing import SignalProcessor
from .normalization import Normalizer
from .segmentation import Segmenter

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """
    Complete preprocessing pipeline for EMAHA-DB1 dataset.
    
    Orchestrates:
    1. Data loading
    2. Signal filtering and denoising
    3. Windowing and phase filtering
    4. Normalization
    5. Train/test splitting
    6. Saving processed data
    """
    
    def __init__(self, config: PreprocessingConfig):
        """
        Initialize pipeline.
        
        Args:
            config: Preprocessing configuration
        """
        self.config = config
        config.validate()
        
        # Initialize components
        self.data_loader = EMAHADataLoader(config.raw_data_path)
        self.signal_processor = SignalProcessor()
        self.normalizer = Normalizer()
        self.segmenter = Segmenter()
        
        # Statistics for normalization
        self.normalization_stats = {}
        
        # Logging
        if config.verbose:
            logging.basicConfig(level=logging.INFO)
    
    def process_single_trial(
        self,
        subject_id: int,
        activity_id: int,
        trial_id: int
    ) -> Tuple[np.ndarray, dict]:
        """
        Process a single trial through the complete pipeline.
        
        Args:
            subject_id: Subject ID
            activity_id: Activity ID
            trial_id: Trial ID
            
        Returns:
            Tuple of:
            - windows: Processed windows, shape [n_windows, n_channels, window_size]
            - metadata: Dictionary with processing information
        """
        # Load trial
        data, markers = self.data_loader.load_trial(subject_id, activity_id, trial_id)
        
        # Signal processing
        data = self.signal_processor.preprocess_signal(
            data,
            self.config.sampling_rate,
            apply_bandpass=self.config.apply_bandpass,
            bandpass_low=self.config.bandpass_low,
            bandpass_high=self.config.bandpass_high,
            bandpass_order=self.config.bandpass_order,
            apply_wavelet=self.config.apply_wavelet_denoising,
            wavelet_name=self.config.wavelet_name,
            wavelet_level=self.config.wavelet_level,
            wavelet_threshold_mode=self.config.wavelet_threshold_mode,
            wavelet_threshold_method=self.config.wavelet_threshold_method
        )
        
        # Determine allowed phases
        allowed_phases = []
        if self.config.use_rest_phase:
            allowed_phases.append(0)
        if self.config.use_action_phase:
            allowed_phases.append(1)
        if self.config.use_release_phase:
            allowed_phases.append(2)
        
        # Segment and filter
        windows, seg_info = self.segmenter.segment_trial(
            data,
            markers,
            self.config.window_size,
            self.config.window_stride,
            allowed_phases,
            self.config.rest_filtering_mode,
            self.config.rest_threshold
        )
        
        metadata = {
            'subject_id': subject_id,
            'activity_id': activity_id,
            'trial_id': trial_id,
            'n_windows': len(windows),
            'segmentation_info': seg_info
        }
        
        return windows, metadata
    
    def process_dataset(self) -> Tuple[Dict, Dict]:
        """
        Process entire dataset.
        
        Returns:
            Tuple of (train_data, test_data) dictionaries
        """
        logger.info("Starting dataset preprocessing...")
        logger.info(f"\n{self.config}")
        
        # Verify dataset
        verification = self.data_loader.verify_dataset_structure(
            self.config.n_subjects,
            self.config.n_classes
        )
        
        if not verification['is_complete']:
            logger.warning(
                f"Dataset incomplete: {len(verification['missing_combinations'])} "
                f"combinations missing"
            )
        
        # Initialize storage
        train_windows_list = []
        train_labels_list = []
        train_subjects_list = []
        train_trials_list = []
        
        test_windows_list = []
        test_labels_list = []
        test_subjects_list = []
        test_trials_list = []
        
        # Process all trials
        all_trials = self.data_loader.get_all_trial_paths()
        
        for subject_id, activity_id, trial_id, file_path in tqdm(
            all_trials, 
            desc="Processing trials",
            disable=not self.config.verbose
        ):
            try:
                # Process trial
                windows, metadata = self.process_single_trial(
                    subject_id, activity_id, trial_id
                )
                
                if len(windows) == 0:
                    logger.warning(
                        f"No windows extracted for S{subject_id:03d} "
                        f"A{activity_id:02d} T{trial_id:02d}"
                    )
                    continue
                
                # Convert label to 0-indexed if needed
                label = activity_id - 1 if self.config.convert_labels_to_zero_indexed else activity_id
                
                # Create labels and metadata arrays
                n_windows = len(windows)
                labels = np.full(n_windows, label, dtype=np.int64)
                subjects = np.full(n_windows, subject_id, dtype=np.int64)
                trials = np.full(n_windows, trial_id, dtype=np.int64)
                
                # Split into train/test
                if trial_id in self.config.train_trial_ids:
                    train_windows_list.append(windows)
                    train_labels_list.append(labels)
                    train_subjects_list.append(subjects)
                    train_trials_list.append(trials)
                elif trial_id in self.config.test_trial_ids:
                    test_windows_list.append(windows)
                    test_labels_list.append(labels)
                    test_subjects_list.append(subjects)
                    test_trials_list.append(trials)
                else:
                    logger.warning(
                        f"Trial {trial_id} not in train or test set, skipping"
                    )
                
            except Exception as e:
                logger.error(
                    f"Error processing S{subject_id:03d} A{activity_id:02d} "
                    f"T{trial_id:02d}: {e}"
                )
                continue
        
        # Concatenate all windows
        logger.info("Concatenating windows...")
        
        train_data = {
            'data': np.concatenate(train_windows_list, axis=0),
            'labels': np.concatenate(train_labels_list, axis=0),
            'subject_ids': np.concatenate(train_subjects_list, axis=0),
            'trial_ids': np.concatenate(train_trials_list, axis=0)
        }
        
        test_data = {
            'data': np.concatenate(test_windows_list, axis=0),
            'labels': np.concatenate(test_labels_list, axis=0),
            'subject_ids': np.concatenate(test_subjects_list, axis=0),
            'trial_ids': np.concatenate(test_trials_list, axis=0)
        }
        
        logger.info(f"Train windows: {len(train_data['data'])}")
        logger.info(f"Test windows: {len(test_data['data'])}")
        
        # Normalization
        logger.info(f"Applying {self.config.normalization_method} normalization...")
        train_data, test_data = self._apply_normalization(train_data, test_data)
        
        return train_data, test_data
    
# Add this method after __init__ in PreprocessingPipeline class:

    def _validate_data(self, data: np.ndarray, stage: str) -> bool:
        """
        Validate data for NaN/Inf values.
        
        Args:
            data: Data to validate
            stage: Name of processing stage (for logging)
            
        Returns:
            True if data is valid, False otherwise
        """
        has_nan = np.any(np.isnan(data))
        has_inf = np.any(np.isinf(data))
        
        if has_nan:
            n_nan = np.sum(np.isnan(data))
            logger.error(f"[{stage}] Data contains {n_nan} NaN values!")
            return False
        
        if has_inf:
            n_inf = np.sum(np.isinf(data))
            logger.error(f"[{stage}] Data contains {n_inf} Inf values!")
            return False
        
        return True

# Replace the _apply_normalization method:

    def _apply_normalization(
        self, 
        train_data: Dict, 
        test_data: Dict
    ) -> Tuple[Dict, Dict]:
        """
        Apply normalization to train and test data with validation.
        
        For z-score and minmax: compute statistics on train, apply to both.
        For mu-law: apply independently (no statistics needed).
        
        Args:
            train_data: Training data dictionary
            test_data: Test data dictionary
            
        Returns:
            Tuple of normalized (train_data, test_data)
        """
        # Validate input data
        logger.info("Validating data before normalization...")
        train_valid = self._validate_data(train_data['data'], "Train (pre-norm)")
        test_valid = self._validate_data(test_data['data'], "Test (pre-norm)")
        
        if not train_valid or not test_valid:
            logger.error("Data contains NaN/Inf before normalization!")
            # Clean data
            train_data['data'] = np.nan_to_num(train_data['data'], nan=0.0, posinf=0.0, neginf=0.0)
            test_data['data'] = np.nan_to_num(test_data['data'], nan=0.0, posinf=0.0, neginf=0.0)
            logger.info("Replaced NaN/Inf with zeros")
        
        if self.config.normalization_method == 'mu_law':
            # Apply mu-law (no statistics needed)
            train_data['data'], stats = self.normalizer.normalize(
                train_data['data'],
                method='mu_law',
                mu=self.config.mu_law_mu
            )
            test_data['data'], _ = self.normalizer.normalize(
                test_data['data'],
                method='mu_law',
                mu=self.config.mu_law_mu
            )
            self.normalization_stats = stats
            
        elif self.config.normalization_method == 'z_score':
            # Compute statistics on training data
            logger.info("Computing z-score statistics on training data...")
            train_data['data'], stats = self.normalizer.normalize(
                train_data['data'],
                method='z_score',
                per_channel=self.config.z_score_per_channel,
                epsilon=1e-8
            )
            
            # Validate train data after normalization
            if not self._validate_data(train_data['data'], "Train (post-norm)"):
                logger.error("Training data contains NaN after normalization!")
                raise ValueError("Normalization failed - training data has NaN values")
            
            # Apply same statistics to test data
            logger.info("Applying normalization to test data...")
            test_data['data'], _ = self.normalizer.normalize(
                test_data['data'],
                method='z_score',
                stats=stats,
                per_channel=self.config.z_score_per_channel,
                epsilon=1e-8
            )
            
            # Validate test data after normalization
            if not self._validate_data(test_data['data'], "Test (post-norm)"):
                logger.error("Test data contains NaN after normalization!")
                raise ValueError("Normalization failed - test data has NaN values")
            
            self.normalization_stats = stats
            
        elif self.config.normalization_method == 'minmax':
            # Compute statistics on training data
            train_data['data'], stats = self.normalizer.normalize(
                train_data['data'],
                method='minmax',
                feature_range=self.config.minmax_range,
                per_channel=True,
                epsilon=1e-8
            )
            
            # Validate train data
            if not self._validate_data(train_data['data'], "Train (post-norm)"):
                raise ValueError("Normalization failed - training data has NaN values")
            
            # Apply same statistics to test data
            test_data['data'], _ = self.normalizer.normalize(
                test_data['data'],
                method='minmax',
                stats=stats,
                feature_range=self.config.minmax_range,
                per_channel=True,
                epsilon=1e-8
            )
            
            # Validate test data
            if not self._validate_data(test_data['data'], "Test (post-norm)"):
                raise ValueError("Normalization failed - test data has NaN values")
            
            self.normalization_stats = stats
            
        elif self.config.normalization_method == 'none':
            logger.info("Skipping normalization")
            self.normalization_stats = {'method': 'none'}
        
        # Final validation
        logger.info("Final validation after normalization...")
        self._validate_data(train_data['data'], "Train (final)")
        self._validate_data(test_data['data'], "Test (final)")
        
        return train_data, test_data
    
    ########################
    def save_processed_data(
        self,
        train_data: Dict,
        test_data: Dict
    ) -> None:
        """
        Save processed data to .npz files.
        
        Args:
            train_data: Training data dictionary
            test_data: Test data dictionary
        """
        output_dir = Path(self.config.processed_data_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save train data
        train_path = output_dir / "train.npz"
        logger.info(f"Saving training data to {train_path}")
        np.savez_compressed(
            train_path,
            data=train_data['data'],
            labels=train_data['labels'],
            subject_ids=train_data['subject_ids'],
            trial_ids=train_data['trial_ids']
        )
        
        # Save test data
        test_path = output_dir / "test.npz"
        logger.info(f"Saving test data to {test_path}")
        np.savez_compressed(
            test_path,
            data=test_data['data'],
            labels=test_data['labels'],
            subject_ids=test_data['subject_ids'],
            trial_ids=test_data['trial_ids']
        )
        
        # Save preprocessing stats
        stats_path = output_dir / "preprocessing_stats.npz"
        logger.info(f"Saving preprocessing stats to {stats_path}")
        
        # Prepare stats dictionary
        stats_to_save = {
            'config': self.config.to_dict(),
            'normalization_stats': self.normalization_stats,
            'metadata': {
                'sampling_rate': self.config.sampling_rate,
                'window_ms': self.config.window_duration_ms,
                'overlap_ms': self.config.overlap_duration_ms,
                'window_size': self.config.window_size,
                'window_stride': self.config.window_stride,
                'n_classes': self.config.n_classes,
                'n_channels': self.config.n_channels,
                'n_subjects': self.config.n_subjects,
                'train_trial_ids': self.config.train_trial_ids,
                'test_trial_ids': self.config.test_trial_ids
            }
        }
        
        np.savez_compressed(stats_path, **stats_to_save)
        
        # Save config as JSON for easy reading
        config_path = output_dir / "config.json"
        self.config.save(config_path)
        
        logger.info("Preprocessing complete!")
    
    def run(self) -> None:
        """
        Run complete preprocessing pipeline.
        """
        # Process dataset
        train_data, test_data = self.process_dataset()
        
        # Save processed data
        self.save_processed_data(train_data, test_data)
        
        # Print summary
        self._print_summary(train_data, test_data)
    
    def _print_summary(self, train_data: Dict, test_data: Dict) -> None:
        """Print preprocessing summary."""
        print("\n" + "="*60)
        print("PREPROCESSING SUMMARY")
        print("="*60)
        print(f"Dataset: {self.config.dataset_name}")
        print(f"Output directory: {self.config.processed_data_path}")
        print()
        print("TRAINING SET:")
        print(f"  Total windows: {len(train_data['data'])}")
        print(f"  Shape: {train_data['data'].shape}")
        print(f"  Unique subjects: {len(np.unique(train_data['subject_ids']))}")
        print(f"  Unique labels: {len(np.unique(train_data['labels']))}")
        print()
        print("TEST SET:")
        print(f"  Total windows: {len(test_data['data'])}")
        print(f"  Shape: {test_data['data'].shape}")
        print(f"  Unique subjects: {len(np.unique(test_data['subject_ids']))}")
        print(f"  Unique labels: {len(np.unique(test_data['labels']))}")
        print()
        print("PREPROCESSING PIPELINE:")
        print(f"  Bandpass filter: {self.config.apply_bandpass}")
        if self.config.apply_bandpass:
            print(f"    {self.config.bandpass_low}-{self.config.bandpass_high} Hz")
        print(f"  Wavelet denoising: {self.config.apply_wavelet_denoising}")
        if self.config.apply_wavelet_denoising:
            print(f"    {self.config.wavelet_name}, level {self.config.wavelet_level}")
        print(f"  Normalization: {self.config.normalization_method}")
        print("="*60 + "\n")