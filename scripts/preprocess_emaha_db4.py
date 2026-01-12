import sys
from pathlib import Path
import logging

# Add project root to path for module imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from preprocessing.pipeline_db4 import PreprocessingPipelineDB4
from utils.logging import setup_logger

# Setup logger for this script
logger = setup_logger(__name__)

# --- GOLD STANDARD CONFIGURATION for EMAHA-DB4 ---
from pathlib import Path

# Resolve paths relative to script location
# phase1/scripts -> project_root/data
DATA_ROOT = Path(__file__).parents[2] / 'data'

CONFIG = {
    # --- Path Configuration ---
    "root_dir": str(DATA_ROOT),
    "mov_idx_csv": r'processed\EMAHA-DB4_windows\DB4_movement_index_with_reps.csv',
    "out_dir": r'processed\EMAHA-DB4', # Standardized output folder
    "train_out_file": "train.npz",
    "test_out_file": "test.npz",
    
    # --- Signal Processing Parameters (Matching DB1) ---
    "original_sampling_rate": 4000,
    "sampling_rate": 2000,
    "apply_bandpass": True,
    "filter_low": 20.0,
    "filter_high": 450.0,
    "apply_wavelet_denoising": True,
    "wavelet_name": "sym8",
    "wavelet_level": 4,
    
    # --- Windowing Parameters (Matching DB1) ---
    "window_ms": 500,
    "overlap_ms": 250,
    "n_channels": 5,
    
    # --- Normalization (Configurable & Upgraded) ---
    "normalization_method": "z_score",
    "z_score_per_channel": True, # Enabled for per-channel normalization
    "z_score_per_subject": True,
}

# --- Calculated Parameters (Do not change) ---
# Based on TARGET sampling rate (2000 Hz)
CONFIG['window_samples'] = int(CONFIG['window_ms'] * CONFIG['sampling_rate'] / 1000)
CONFIG['step_samples'] = int((CONFIG['window_ms'] - CONFIG['overlap_ms']) * CONFIG['sampling_rate'] / 1000)

def main():
    """Main entry point for the preprocessing pipeline."""
    try:
        logger.info("--- Starting EMAHA-DB4 Preprocessing (Gold Standard Method) ---")
        pipeline = PreprocessingPipelineDB4(config=CONFIG)
        pipeline.run()
        logger.info("--- EMAHA-DB4 Preprocessing Complete ---")
    except Exception as e:
        logger.error(f"Pipeline failed with an unexpected error: {e}", exc_info=True)

if __name__ == "__main__":
    main()