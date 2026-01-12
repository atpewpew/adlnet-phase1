"""
Main script to preprocess EMAHA-DB1 dataset.

Usage:
    python scripts/preprocess_emaha_db1.py
"""

import sys
from pathlib import Path
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.config import PreprocessingConfig
from preprocessing.pipeline import PreprocessingPipeline


def main():
    """Run preprocessing pipeline."""
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create configuration
    # Resolve paths relative to script
    project_root = Path(__file__).parent.parent
    data_root = project_root.parent / "data"
    
    config = PreprocessingConfig(
        # Dataset paths
        dataset_name="EMAHA-DB1",
        raw_data_path=str(data_root / "raw" / "EMAHA-DB1"),
        processed_data_path=str(data_root / "processed" / "EMAHA-DB1"),
        
        # Dataset properties
        n_subjects=25,
        n_classes=21,
        n_channels=5,
        sampling_rate=2000,
        
        # Train/test split
        train_trial_ids=[1, 3, 4, 6, 8, 9, 10],
        test_trial_ids=[2, 5, 7],
        
        # Phase selection
        use_rest_phase=False,
        use_action_phase=True,
        use_release_phase=True,
        rest_filtering_mode='majority',
        rest_threshold=0.5,
        
        # Windowing
        window_duration_ms=500,
        overlap_duration_ms=250,
        
        # Signal processing
        apply_bandpass=True,
        bandpass_low=20.0,
        bandpass_high=450.0,
        bandpass_order=4,
        
        apply_wavelet_denoising=True,
        wavelet_name='sym8',
        wavelet_level=5,
        wavelet_threshold_mode='soft',
        wavelet_threshold_method='universal',
        
        # Normalization - YOU CAN CHANGE THIS
        normalization_method='mu_law',  # or 'mu_law', 'minmax', 'none'
        mu_law_mu=256,
        z_score_per_channel=True,
        
        # Options
        convert_labels_to_zero_indexed=True,
        verbose=True
    )
    
    # Validate configuration
    config.validate()
    
    # Create and run pipeline
    pipeline = PreprocessingPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()