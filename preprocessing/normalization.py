"""
Normalization methods for EMG signals with NaN safeguards.
"""

import numpy as np
from typing import Tuple, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class Normalizer:
    """
    EMG signal normalization utilities.
    
    Supports multiple normalization strategies with robust NaN handling:
    - μ-law normalization
    - Z-score normalization
    - Min-Max normalization
    """
    
    @staticmethod
    def mu_law_normalization(
        data: np.ndarray,
        mu: int = 256
    ) -> np.ndarray:
        """
        Apply μ-law normalization to EMG signal.
        
        Formula: F(x) = sign(x) * ln(1 + μ|x|) / ln(1 + μ)
        
        This nonlinear normalization amplifies small-magnitude signals
        while compressing large-magnitude signals, which is beneficial
        for EMG where important information often lies near zero.
        
        Args:
            data: Input signal, any shape
            mu: μ parameter (typically 256 or 2048)
            
        Returns:
            Normalized signal, same shape as input
        """
        # Handle NaN/Inf in input
        if np.any(np.isnan(data)) or np.any(np.isinf(data)):
            logger.warning("Input data contains NaN/Inf, replacing with zeros")
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        
        normalized = np.sign(data) * np.log1p(mu * np.abs(data)) / np.log1p(mu)
        
        # Validate output
        if np.any(np.isnan(normalized)) or np.any(np.isinf(normalized)):
            logger.error("μ-law normalization produced NaN/Inf values")
            return np.zeros_like(data)
        
        return normalized
    
    @staticmethod
    def mu_law_denormalization(
        data: np.ndarray,
        mu: int = 256
    ) -> np.ndarray:
        """
        Inverse of μ-law normalization.
        
        Args:
            data: Normalized signal
            mu: μ parameter used in normalization
            
        Returns:
            Denormalized signal
        """
        denormalized = np.sign(data) * (np.power(1 + mu, np.abs(data)) - 1) / mu
        return denormalized
    
    @staticmethod
    def z_score_normalization(
        data: np.ndarray,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        per_channel: bool = True,
        epsilon: float = 1e-8
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply z-score (standard) normalization with NaN safeguards.
        
        Formula: z = (x - μ) / σ
        
        Includes safeguards:
        - Minimum std threshold to prevent division by zero
        - NaN/Inf handling in input data
        - Validation of output
        
        Args:
            data: Input signal, shape [..., n_channels, n_samples] or [n_samples]
            mean: Pre-computed mean (if None, computed from data)
            std: Pre-computed std (if None, computed from data)
            per_channel: If True, compute separate stats per channel
            epsilon: Minimum std threshold for numerical stability
            
        Returns:
            Tuple of (normalized_data, mean, std)
        """
        # Handle NaN/Inf in input
        if np.any(np.isnan(data)):
            n_nan = np.sum(np.isnan(data))
            logger.warning(f"Input data contains {n_nan} NaN values, replacing with zeros")
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        
        if np.any(np.isinf(data)):
            n_inf = np.sum(np.isinf(data))
            logger.warning(f"Input data contains {n_inf} Inf values, clipping")
            data = np.clip(data, -1e10, 1e10)
        
        # Compute statistics if not provided
        if mean is None or std is None:
            if per_channel and data.ndim >= 2:
                # Compute per channel: mean over all but channel dimension
                # Assuming shape [..., n_channels, n_samples]
                axes = tuple(range(data.ndim - 2)) + (data.ndim - 1,)
                mean = np.mean(data, axis=axes, keepdims=True)
                std = np.std(data, axis=axes, keepdims=True)
            else:
                # Global normalization
                mean = np.mean(data)
                std = np.std(data)
                if np.isscalar(std):
                    std = np.array(std)
                if np.isscalar(mean):
                    mean = np.array(mean)
        
        # Ensure std has minimum threshold to prevent division by zero
        # This handles flat channels (std=0)
        std_safe = np.maximum(std, epsilon)
        
        # Check for channels with very low std
        if per_channel and data.ndim >= 2:
            flat_channels = np.where(std < epsilon)[0] if std.ndim > 0 else []
            if len(flat_channels) > 0:
                logger.warning(
                    f"Found {len(flat_channels)} channel(s) with std < {epsilon}, "
                    f"using epsilon={epsilon} for normalization"
                )
        
        # Normalize
        normalized = (data - mean) / std_safe
        
        # Final validation
        if np.any(np.isnan(normalized)):
            n_nan = np.sum(np.isnan(normalized))
            logger.error(f"Z-score normalization produced {n_nan} NaN values")
            # Find problematic channels
            if normalized.ndim >= 2:
                for ch in range(normalized.shape[-2] if normalized.ndim > 2 else normalized.shape[0]):
                    if normalized.ndim == 2:
                        ch_data = normalized[ch]
                    else:
                        ch_data = normalized[:, ch, :]
                    
                    if np.any(np.isnan(ch_data)):
                        logger.error(f"Channel {ch} contains NaN after normalization")
            
            # Replace NaN with zeros as fallback
            normalized = np.nan_to_num(normalized, nan=0.0)
        
        if np.any(np.isinf(normalized)):
            n_inf = np.sum(np.isinf(normalized))
            logger.warning(f"Z-score normalization produced {n_inf} Inf values, clipping")
            normalized = np.clip(normalized, -1e10, 1e10)
        
        return normalized, mean, std_safe
    
    @staticmethod
    def minmax_normalization(
        data: np.ndarray,
        min_val: Optional[np.ndarray] = None,
        max_val: Optional[np.ndarray] = None,
        feature_range: Tuple[float, float] = (-1, 1),
        per_channel: bool = True,
        epsilon: float = 1e-8
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply min-max normalization with NaN safeguards.
        
        Formula: x_scaled = (x - min) / (max - min) * (range_max - range_min) + range_min
        
        Args:
            data: Input signal
            min_val: Pre-computed min (if None, computed from data)
            max_val: Pre-computed max (if None, computed from data)
            feature_range: Target range (min, max)
            per_channel: If True, compute separate stats per channel
            epsilon: Small constant for numerical stability
            
        Returns:
            Tuple of (normalized_data, min_val, max_val)
        """
        # Handle NaN/Inf in input
        if np.any(np.isnan(data)) or np.any(np.isinf(data)):
            logger.warning("Input data contains NaN/Inf, replacing")
            data = np.nan_to_num(data, nan=0.0, posinf=1e10, neginf=-1e10)
        
        if min_val is None or max_val is None:
            if per_channel and data.ndim >= 2:
                axes = tuple(range(data.ndim - 2)) + (data.ndim - 1,)
                min_val = np.min(data, axis=axes, keepdims=True)
                max_val = np.max(data, axis=axes, keepdims=True)
            else:
                min_val = np.min(data)
                max_val = np.max(data)
        
        # Ensure min != max (prevent division by zero)
        data_range = max_val - min_val
        data_range_safe = np.maximum(data_range, epsilon)
        
        # Check for flat channels
        if per_channel and data.ndim >= 2:
            flat_channels = np.where(data_range < epsilon)[0] if data_range.ndim > 0 else []
            if len(flat_channels) > 0:
                logger.warning(
                    f"Found {len(flat_channels)} channel(s) with range < {epsilon}"
                )
        
        # Scale to [0, 1]
        scaled = (data - min_val) / data_range_safe
        
        # Scale to feature_range
        range_min, range_max = feature_range
        normalized = scaled * (range_max - range_min) + range_min
        
        # Validate output
        if np.any(np.isnan(normalized)) or np.any(np.isinf(normalized)):
            logger.error("MinMax normalization produced NaN/Inf values")
            normalized = np.nan_to_num(normalized, nan=0.0)
        
        return normalized, min_val, max_val
    
    @staticmethod
    def minmax_per_window_normalization(
        data: np.ndarray,
        feature_range: Tuple[float, float] = (-1, 1),
        epsilon: float = 1e-8
    ) -> np.ndarray:
        """
        Apply per-window, per-channel min-max normalization.
        
        Each window is normalized independently based on its own min/max values.
        This removes amplitude differences between trials/subjects but preserves
        the relative shape of the signal within each window.
        
        Formula for each channel c in each window:
            W'_c = (range_max - range_min) * (W_c - min_c) / (max_c - min_c + ε) + range_min
        
        For feature_range=(-1, 1):
            W'_c = 2 * (W_c - min_c) / (max_c - min_c + ε) - 1
        
        Args:
            data: Input signal, shape [n_windows, n_channels, n_samples]
            feature_range: Target range (min, max), default (-1, 1)
            epsilon: Small constant for numerical stability
            
        Returns:
            Normalized data, same shape as input
        """
        # Handle NaN/Inf in input
        if np.any(np.isnan(data)) or np.any(np.isinf(data)):
            logger.warning("Input data contains NaN/Inf, replacing")
            data = np.nan_to_num(data, nan=0.0, posinf=1e10, neginf=-1e10)
        
        n_windows, n_channels, n_samples = data.shape
        normalized = np.zeros_like(data)
        
        range_min, range_max = feature_range
        scale = range_max - range_min  # For (-1, 1) this is 2
        
        for i in range(n_windows):
            for c in range(n_channels):
                channel_data = data[i, c, :]
                min_val = np.min(channel_data)
                max_val = np.max(channel_data)
                
                # Normalize to feature_range
                # Formula: scale * (x - min) / (max - min + eps) + range_min
                data_range = max_val - min_val + epsilon
                normalized[i, c, :] = scale * (channel_data - min_val) / data_range + range_min
        
        # Validate output
        if np.any(np.isnan(normalized)) or np.any(np.isinf(normalized)):
            logger.error("Per-window MinMax normalization produced NaN/Inf values")
            normalized = np.nan_to_num(normalized, nan=0.0)
        
        return normalized
    
    @staticmethod
    def normalize(
        data: np.ndarray,
        method: str = 'mu_law',
        stats: Optional[Dict] = None,
        **kwargs
    ) -> Tuple[np.ndarray, Dict]:
        """
        Unified normalization interface with robust error handling.
        
        Args:
            data: Input signal
            method: Normalization method ('mu_law', 'z_score', 'minmax', 'minmax_per_window', 'none')
            stats: Pre-computed statistics (for applying same normalization)
            **kwargs: Method-specific parameters
            
        Returns:
            Tuple of (normalized_data, statistics_dict)
        """
        if method == 'mu_law':
            mu = kwargs.get('mu', 256)
            normalized = Normalizer.mu_law_normalization(data, mu)
            stats_dict = {'method': 'mu_law', 'mu': mu}
            
        elif method == 'z_score':
            per_channel = kwargs.get('per_channel', True)
            epsilon = kwargs.get('epsilon', 1e-8)
            mean = stats.get('mean') if stats else None
            std = stats.get('std') if stats else None
            
            normalized, mean, std = Normalizer.z_score_normalization(
                data, mean, std, per_channel, epsilon
            )
            stats_dict = {
                'method': 'z_score',
                'mean': mean,
                'std': std,
                'per_channel': per_channel,
                'epsilon': epsilon
            }
            
        elif method == 'minmax':
            per_channel = kwargs.get('per_channel', True)
            feature_range = kwargs.get('feature_range', (-1, 1))
            epsilon = kwargs.get('epsilon', 1e-8)
            min_val = stats.get('min') if stats else None
            max_val = stats.get('max') if stats else None
            
            normalized, min_val, max_val = Normalizer.minmax_normalization(
                data, min_val, max_val, feature_range, per_channel, epsilon
            )
            stats_dict = {
                'method': 'minmax',
                'min': min_val,
                'max': max_val,
                'feature_range': feature_range,
                'per_channel': per_channel,
                'epsilon': epsilon
            }
        
        elif method == 'minmax_per_window':
            feature_range = kwargs.get('feature_range', (-1, 1))
            epsilon = kwargs.get('epsilon', 1e-8)
            
            normalized = Normalizer.minmax_per_window_normalization(
                data, feature_range, epsilon
            )
            stats_dict = {
                'method': 'minmax_per_window',
                'feature_range': feature_range,
                'epsilon': epsilon,
                'note': 'Per-window normalization - no global stats stored'
            }
            
        elif method == 'none':
            normalized = data
            stats_dict = {'method': 'none'}
            
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return normalized, stats_dict