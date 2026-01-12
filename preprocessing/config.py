"""
Configuration management for EMG preprocessing pipeline.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Literal, Optional
import json
from pathlib import Path


@dataclass
class PreprocessingConfig:
    """
    Comprehensive configuration for EMG signal preprocessing.
    
    This configuration supports multiple preprocessing strategies and
    maintains full reproducibility of the preprocessing pipeline.
    """
    
    # ==================== Dataset Configuration ====================
    dataset_name: str = "EMAHA-DB1"
    raw_data_path: str = str(Path(__file__).parents[2] / "data" / "raw" / "EMAHA-DB1")
    processed_data_path: str = str(Path(__file__).parents[2] / "data" / "processed" / "EMAHA-DB1")
    
    n_subjects: int = 25
    n_classes: int = 21
    n_channels: int = 5
    sampling_rate: int = 2000  # Hz
    
    # ==================== Train/Test Split ====================
    # For trial-based split
    train_trial_ids: List[int] = field(default_factory=lambda: [1, 3, 4, 6, 8, 9, 10])
    test_trial_ids: List[int] = field(default_factory=lambda: [2, 5, 7])
    
    # For LOSO (Leave-One-Subject-Out) split
    split_mode: Literal['trial', 'loso'] = 'trial'
    test_subject_id: int = 25  # Subject to hold out for testing (only used if split_mode='loso')
    
    # ==================== Phase Selection ====================
    use_rest_phase: bool = False      # Marker = 0
    use_action_phase: bool = True     # Marker = 1
    use_release_phase: bool = True    # Marker = 2 (if available)
    
    # Rest filtering strategy for windowing
    rest_filtering_mode: Literal['center', 'majority', 'any'] = 'majority'
    # 'center': Remove if window center is in rest phase
    # 'majority': Remove if >50% of window is rest phase
    # 'any': Remove if any part of window is rest phase
    
    rest_threshold: float = 0.5  # For 'majority' mode
    
    # ==================== Windowing Configuration ====================
    window_duration_ms: int = 500    # milliseconds
    overlap_duration_ms: int = 250   # milliseconds
    
    @property
    def window_size(self) -> int:
        """Window size in samples."""
        return int(self.window_duration_ms * self.sampling_rate / 1000)
    
    @property
    def window_stride(self) -> int:
        """Window stride in samples."""
        return int((self.window_duration_ms - self.overlap_duration_ms) * 
                   self.sampling_rate / 1000)
    
    @property
    def overlap_ratio(self) -> float:
        """Overlap ratio (0-1)."""
        return self.overlap_duration_ms / self.window_duration_ms
    
    # ==================== Signal Processing ====================
    
    # Bandpass filtering
    apply_bandpass: bool = True
    bandpass_low: float = 20.0       # Hz
    bandpass_high: float = 450.0     # Hz
    bandpass_order: int = 4          # Filter order
    
    # Wavelet denoising
    apply_wavelet_denoising: bool = True
    wavelet_name: str = 'sym8'       # Symlet-8
    wavelet_level: int = 5           # Decomposition level
    wavelet_threshold_mode: Literal['soft', 'hard'] = 'soft'
    wavelet_threshold_method: Literal['universal', 'minimax', 'sqtwolog'] = 'universal'
    
    # ==================== Normalization ====================
    normalization_method: Literal['mu_law', 'z_score', 'minmax', 'minmax_per_window', 'none'] = 'z_score'
    
    # μ-law parameters
    mu_law_mu: int = 255
    
    # Z-score parameters
    z_score_per_channel: bool = True
    z_score_per_subject: bool = True
    
    # MinMax parameters
    minmax_range: tuple = (-1, 1)
    
    # ==================== Processing Options ====================
    convert_labels_to_zero_indexed: bool = True
    
    # Logging and debugging
    verbose: bool = True
    save_intermediate_steps: bool = False  # For debugging
    
    # Random seed for reproducibility
    random_seed: int = 42
    
    # ==================== Validation ====================
    def validate(self) -> None:
        """Validate configuration parameters."""
        assert self.sampling_rate > 0, "Sampling rate must be positive"
        assert self.n_channels > 0, "Number of channels must be positive"
        assert self.n_classes > 0, "Number of classes must be positive"
        assert self.n_subjects > 0, "Number of subjects must be positive"
        
        assert self.window_duration_ms > 0, "Window duration must be positive"
        assert 0 <= self.overlap_duration_ms < self.window_duration_ms, \
            "Overlap must be in [0, window_duration)"
        
        assert self.bandpass_low > 0, "Bandpass low cutoff must be positive"
        assert self.bandpass_high <= self.sampling_rate / 2, \
            "Bandpass high cutoff must be <= Nyquist frequency"
        assert self.bandpass_low < self.bandpass_high, \
            "Bandpass low cutoff must be less than high cutoff"
        
        assert self.wavelet_level > 0, "Wavelet level must be positive"
        assert self.mu_law_mu > 0, "μ-law μ parameter must be positive"
        
        assert 0 < self.rest_threshold <= 1.0, "Rest threshold must be in (0, 1]"
        
        # Check that at least one phase is selected
        assert any([self.use_rest_phase, self.use_action_phase, self.use_release_phase]), \
            "At least one phase must be selected"
    
    # ==================== Serialization ====================
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def save(self, filepath: Path) -> None:
        """Save configuration to JSON file."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=4)
    
    @classmethod
    def load(cls, filepath: Path) -> 'PreprocessingConfig':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)
    
    def __str__(self) -> str:
        """Pretty print configuration."""
        lines = ["=" * 60]
        lines.append("EMG PREPROCESSING CONFIGURATION")
        lines.append("=" * 60)
        
        for key, value in self.to_dict().items():
            lines.append(f"{key:.<40} {value}")
        
        lines.append("=" * 60)
        return "\n".join(lines)


# ==================== Default Configurations ====================

def get_default_config() -> PreprocessingConfig:
    """Get default configuration for EMAHA-DB1."""
    return PreprocessingConfig()


def get_minimal_config() -> PreprocessingConfig:
    """Get minimal preprocessing configuration (no filtering/denoising)."""
    config = PreprocessingConfig()
    config.apply_bandpass = False
    config.apply_wavelet_denoising = False
    config.normalization_method = 'none'
    return config


def get_zcore_config() -> PreprocessingConfig:
    """Get configuration with z-score normalization instead of μ-law."""
    config = PreprocessingConfig()
    config.normalization_method = 'z_score'
    return config