"""
LOSO (Leave-One-Subject-Out) preprocessing script for EMAHA-DB1 dataset.

This script preprocesses the raw EMAHA-DB1 data using LOSO split:
- Test set: Subject 25 (all trials)
- Train set: Subjects 1-24 (all trials)
- Normalization: Per-window MinMax to [-1, 1]
- All other preprocessing is identical to trial-based split

Usage:
    python scripts/preprocess_emaha_db1_loso.py
    python scripts/preprocess_emaha_db1_loso.py --test_subject 10  # Use different test subject
"""

import sys
from pathlib import Path
import logging
import argparse
import numpy as np
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.config import PreprocessingConfig
from preprocessing.data_loader import EMAHADataLoader
from preprocessing.signal_processing import SignalProcessor
from preprocessing.normalization import Normalizer
from preprocessing.segmentation import Segmenter

logger = logging.getLogger(__name__)


class LOSOPreprocessingPipeline:
    """
    LOSO (Leave-One-Subject-Out) preprocessing pipeline for EMAHA-DB1.
    
    Key differences from trial-based pipeline:
    1. Split by subject instead of trial
    2. Per-window MinMax normalization (no global stats needed)
    3. All trials from test subject go to test set
    """
    
    def __init__(self, config: PreprocessingConfig):
        """
        Initialize LOSO pipeline.
        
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
    ):
        """
        Process a single trial through signal processing and segmentation.
        
        Args:
            subject_id: Subject ID
            activity_id: Activity ID
            trial_id: Trial ID
            
        Returns:
            Tuple of (windows, metadata) or (None, None) if processing fails
        """
        try:
            # Load trial
            data, markers = self.data_loader.load_trial(subject_id, activity_id, trial_id)
            
            # Signal processing (bandpass filter + wavelet denoising)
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
            
            # Segment and filter by phase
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
            
        except Exception as e:
            logger.error(
                f"Error processing S{subject_id:03d} A{activity_id:02d} "
                f"T{trial_id:02d}: {e}"
            )
            return None, None
    
    def process_dataset(self):
        """
        Process entire dataset with LOSO split.
        
        Returns:
            Tuple of (train_data, test_data) dictionaries
        """
        logger.info("Starting LOSO dataset preprocessing...")
        logger.info(f"Test Subject: {self.config.test_subject_id}")
        logger.info(f"Normalization: {self.config.normalization_method}")
        logger.info(f"\n{self.config}")
        
        # Verify dataset structure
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
            # Process trial
            windows, metadata = self.process_single_trial(
                subject_id, activity_id, trial_id
            )
            
            if windows is None or len(windows) == 0:
                if windows is not None:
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
            
            # LOSO Split: by subject
            if subject_id == self.config.test_subject_id:
                # Test set: all trials from test subject
                test_windows_list.append(windows)
                test_labels_list.append(labels)
                test_subjects_list.append(subjects)
                test_trials_list.append(trials)
            else:
                # Train set: all trials from other subjects
                train_windows_list.append(windows)
                train_labels_list.append(labels)
                train_subjects_list.append(subjects)
                train_trials_list.append(trials)
        
        # Concatenate all windows
        logger.info("Concatenating windows...")
        
        if len(train_windows_list) == 0:
            raise ValueError("No training windows collected!")
        if len(test_windows_list) == 0:
            raise ValueError(f"No test windows collected for subject {self.config.test_subject_id}!")
        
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
        
        logger.info(f"Train windows: {len(train_data['data'])} (Subjects: {np.unique(train_data['subject_ids']).tolist()})")
        logger.info(f"Test windows: {len(test_data['data'])} (Subject: {self.config.test_subject_id})")
        
        # Apply normalization
        logger.info(f"Applying {self.config.normalization_method} normalization...")
        train_data, test_data = self._apply_normalization(train_data, test_data)
        
        return train_data, test_data
    
    def _validate_data(self, data: np.ndarray, stage: str) -> bool:
        """Validate data for NaN/Inf values."""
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
    
    def _apply_normalization(self, train_data, test_data):
        """
        Apply normalization to train and test data.
        
        For minmax_per_window: Each window is normalized independently.
        No global stats needed - same normalization applies to train and test.
        """
        # Validate input data
        logger.info("Validating data before normalization...")
        train_valid = self._validate_data(train_data['data'], "Train (pre-norm)")
        test_valid = self._validate_data(test_data['data'], "Test (pre-norm)")
        
        if not train_valid or not test_valid:
            logger.warning("Data contains NaN/Inf before normalization, cleaning...")
            train_data['data'] = np.nan_to_num(train_data['data'], nan=0.0, posinf=0.0, neginf=0.0)
            test_data['data'] = np.nan_to_num(test_data['data'], nan=0.0, posinf=0.0, neginf=0.0)
        
        if self.config.normalization_method == 'minmax_per_window':
            # Per-window normalization - applied independently to each window
            logger.info("Applying per-window MinMax normalization to [-1, 1]...")
            
            train_data['data'], stats = self.normalizer.normalize(
                train_data['data'],
                method='minmax_per_window',
                feature_range=(-1, 1)
            )
            
            test_data['data'], _ = self.normalizer.normalize(
                test_data['data'],
                method='minmax_per_window',
                feature_range=(-1, 1)
            )
            
            self.normalization_stats = stats
            
        elif self.config.normalization_method == 'z_score':
            # Z-score: compute stats on train, apply to both
            logger.info("Computing z-score statistics on training data...")
            train_data['data'], stats = self.normalizer.normalize(
                train_data['data'],
                method='z_score',
                per_channel=self.config.z_score_per_channel,
                epsilon=1e-8
            )
            
            test_data['data'], _ = self.normalizer.normalize(
                test_data['data'],
                method='z_score',
                stats=stats,
                per_channel=self.config.z_score_per_channel,
                epsilon=1e-8
            )
            
            self.normalization_stats = stats
            
        elif self.config.normalization_method == 'mu_law':
            # Mu-law: no stats needed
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
            
        elif self.config.normalization_method == 'minmax':
            # Global minmax: compute on train, apply to both
            train_data['data'], stats = self.normalizer.normalize(
                train_data['data'],
                method='minmax',
                feature_range=self.config.minmax_range,
                per_channel=True,
                epsilon=1e-8
            )
            
            test_data['data'], _ = self.normalizer.normalize(
                test_data['data'],
                method='minmax',
                stats=stats,
                feature_range=self.config.minmax_range,
                per_channel=True,
                epsilon=1e-8
            )
            self.normalization_stats = stats
            
        elif self.config.normalization_method == 'none':
            logger.info("Skipping normalization")
            self.normalization_stats = {'method': 'none'}
        
        else:
            raise ValueError(f"Unknown normalization method: {self.config.normalization_method}")
        
        # Final validation
        logger.info("Final validation after normalization...")
        self._validate_data(train_data['data'], "Train (final)")
        self._validate_data(test_data['data'], "Test (final)")
        
        # Log data ranges
        logger.info(
            f"Train data range: [{train_data['data'].min():.4f}, {train_data['data'].max():.4f}]"
        )
        logger.info(
            f"Test data range: [{test_data['data'].min():.4f}, {test_data['data'].max():.4f}]"
        )
        
        return train_data, test_data
    
    def save_processed_data(self, train_data, test_data):
        """Save processed data to .npz files."""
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
        
        stats_to_save = {
            'config': self.config.to_dict(),
            'normalization_stats': self.normalization_stats,
            'metadata': {
                'split_mode': 'loso',
                'test_subject_id': self.config.test_subject_id,
                'sampling_rate': self.config.sampling_rate,
                'window_ms': self.config.window_duration_ms,
                'overlap_ms': self.config.overlap_duration_ms,
                'window_size': self.config.window_size,
                'window_stride': self.config.window_stride,
                'n_classes': self.config.n_classes,
                'n_channels': self.config.n_channels,
                'n_subjects': self.config.n_subjects,
                'train_subjects': [s for s in range(1, self.config.n_subjects + 1) 
                                   if s != self.config.test_subject_id],
                'normalization_method': self.config.normalization_method
            }
        }
        
        np.savez_compressed(stats_path, **stats_to_save)
        
        # Save config as JSON for easy reading
        config_path = output_dir / "config.json"
        self.config.save(config_path)
        
        logger.info("Preprocessing complete!")
    
    def run(self):
        """Run complete LOSO preprocessing pipeline."""
        # Process dataset
        train_data, test_data = self.process_dataset()
        
        # Save processed data
        self.save_processed_data(train_data, test_data)
        
        # Print summary
        self._print_summary(train_data, test_data)
    
    def _print_summary(self, train_data, test_data):
        """Print preprocessing summary."""
        print("\n" + "="*70)
        print("LOSO PREPROCESSING SUMMARY")
        print("="*70)
        print(f"Dataset: {self.config.dataset_name}")
        print(f"Split Mode: LOSO (Leave-One-Subject-Out)")
        print(f"Test Subject: {self.config.test_subject_id}")
        print(f"Output directory: {self.config.processed_data_path}")
        print()
        print("TRAINING SET:")
        print(f"  Total windows: {len(train_data['data'])}")
        print(f"  Shape: {train_data['data'].shape}")
        print(f"  Subjects: {sorted(np.unique(train_data['subject_ids']).tolist())}")
        print(f"  Unique labels: {len(np.unique(train_data['labels']))}")
        print(f"  Data range: [{train_data['data'].min():.4f}, {train_data['data'].max():.4f}]")
        print()
        print("TEST SET:")
        print(f"  Total windows: {len(test_data['data'])}")
        print(f"  Shape: {test_data['data'].shape}")
        print(f"  Subject: {self.config.test_subject_id}")
        print(f"  Unique labels: {len(np.unique(test_data['labels']))}")
        print(f"  Data range: [{test_data['data'].min():.4f}, {test_data['data'].max():.4f}]")
        print()
        print("PREPROCESSING PIPELINE:")
        print(f"  Bandpass filter: {self.config.apply_bandpass}")
        if self.config.apply_bandpass:
            print(f"    Range: {self.config.bandpass_low}-{self.config.bandpass_high} Hz")
        print(f"  Wavelet denoising: {self.config.apply_wavelet_denoising}")
        if self.config.apply_wavelet_denoising:
            print(f"    Wavelet: {self.config.wavelet_name}, level {self.config.wavelet_level}")
        print(f"  Normalization: {self.config.normalization_method}")
        if self.config.normalization_method == 'minmax_per_window':
            print(f"    Range: [-1, 1] (per-window, per-channel)")
        print("="*70 + "\n")


def main():
    """Run LOSO preprocessing pipeline."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="LOSO preprocessing for EMAHA-DB1"
    )
    parser.add_argument(
        '--test_subject', 
        type=int, 
        default=25,
        help='Subject ID to use as test set (default: 25)'
    )
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    test_subject_id = args.test_subject
    
    # Create configuration - exactly same as trial-based EXCEPT:
    # 1. split_mode = 'loso'
    # 2. test_subject_id = 25 (or specified)
    # 3. normalization_method = 'minmax_per_window'
    # 4. output path includes LOSO identifier
    
    # Resolving paths relative to script location
    # script is in phase1/scripts/
    # phase1 root is script.parent.parent
    # data is in phase1_root/../data
    project_root = Path(__file__).parent.parent
    data_root = project_root.parent / "data"
    
    config = PreprocessingConfig(
        # Dataset paths
        dataset_name="EMAHA-DB1-LOSO",
        raw_data_path=str(data_root / "raw" / "EMAHA-DB1"),
        processed_data_path=str(data_root / "processed" / f"EMAHA-DB1-LOSO-S{test_subject_id}"),
        
        # Dataset properties (same as trial-based)
        n_subjects=25,
        n_classes=21,
        n_channels=5,
        sampling_rate=2000,
        
        # LOSO split configuration
        split_mode='loso',
        test_subject_id=test_subject_id,
        
        # Trial IDs not used for LOSO but keeping for compatibility
        train_trial_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        test_trial_ids=[],
        
        # Phase selection (same as trial-based)
        use_rest_phase=False,
        use_action_phase=True,
        use_release_phase=True,
        rest_filtering_mode='majority',
        rest_threshold=0.5,
        
        # Windowing (same as trial-based)
        window_duration_ms=500,
        overlap_duration_ms=250,
        
        # Signal processing (same as trial-based)
        apply_bandpass=True,
        bandpass_low=20.0,
        bandpass_high=450.0,
        bandpass_order=4,
        
        apply_wavelet_denoising=True,
        wavelet_name='sym8',
        wavelet_level=5,
        wavelet_threshold_mode='soft',
        wavelet_threshold_method='universal',
        
        # Normalization - Per-Window MinMax to [-1, 1]
        normalization_method='minmax_per_window',
        minmax_range=(-1, 1),
        
        # Options (same as trial-based)
        convert_labels_to_zero_indexed=True,
        verbose=True
    )
    
    # Validate configuration
    config.validate()
    
    # Create and run pipeline
    pipeline = LOSOPreprocessingPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
