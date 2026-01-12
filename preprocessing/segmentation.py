"""
Windowing and segmentation utilities for EMG signals.
"""

import numpy as np
from typing import Tuple, List, Optional


class Segmenter:
    """
    EMG signal segmentation and windowing utilities.
    """
    
    @staticmethod
    def sliding_window(
        data: np.ndarray,
        window_size: int,
        stride: int,
        markers: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply sliding window to signal.
        
        Args:
            data: Input signal, shape [n_channels, n_samples]
            window_size: Window size in samples
            stride: Stride (step size) in samples
            markers: Optional phase markers, shape [n_samples]
            
        Returns:
            Tuple of:
            - windows: Array of shape [n_windows, n_channels, window_size]
            - window_markers: If markers provided, array of shape [n_windows, window_size]
        """
        n_channels, n_samples = data.shape
        
        # Calculate number of windows
        n_windows = (n_samples - window_size) // stride + 1
        
        if n_windows <= 0:
            # Signal too short for even one window
            return np.array([]).reshape(0, n_channels, window_size), None
        
        # Pre-allocate array
        windows = np.zeros((n_windows, n_channels, window_size), dtype=data.dtype)
        
        # Extract windows
        for i in range(n_windows):
            start_idx = i * stride
            end_idx = start_idx + window_size
            windows[i] = data[:, start_idx:end_idx]
        
        # Extract corresponding markers if provided
        window_markers = None
        if markers is not None:
            window_markers = np.zeros((n_windows, window_size), dtype=markers.dtype)
            for i in range(n_windows):
                start_idx = i * stride
                end_idx = start_idx + window_size
                window_markers[i] = markers[start_idx:end_idx]
        
        return windows, window_markers
    
    @staticmethod
    def filter_windows_by_phase(
        windows: np.ndarray,
        window_markers: np.ndarray,
        allowed_phases: List[int],
        filtering_mode: str = 'majority',
        threshold: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Filter windows based on phase markers.
        
        Implements Option 2: Window entire trial, then filter out unwanted windows.
        
        Args:
            windows: Array of windows, shape [n_windows, n_channels, window_size]
            window_markers: Phase markers for each window, shape [n_windows, window_size]
            allowed_phases: List of allowed phase values (e.g., [1, 2] for action+release)
            filtering_mode: How to determine if window should be kept
                - 'center': Keep if center sample is in allowed phase
                - 'majority': Keep if >threshold fraction is in allowed phase
                - 'any': Keep if any sample is in allowed phase
                - 'all': Keep only if all samples are in allowed phase
            threshold: Threshold for 'majority' mode (0-1)
            
        Returns:
            Tuple of:
            - filtered_windows: Windows that pass the filter
            - kept_indices: Original indices of kept windows
        """
        n_windows, n_channels, window_size = windows.shape
        keep_mask = np.zeros(n_windows, dtype=bool)
        
        for i in range(n_windows):
            markers = window_markers[i]
            
            if filtering_mode == 'center':
                # Check center sample
                center_idx = window_size // 2
                keep_mask[i] = markers[center_idx] in allowed_phases
                
            elif filtering_mode == 'majority':
                # Check if majority of samples are in allowed phases
                allowed_count = np.sum(np.isin(markers, allowed_phases))
                fraction = allowed_count / window_size
                keep_mask[i] = fraction > threshold
                
            elif filtering_mode == 'any':
                # Check if any sample is in allowed phase
                keep_mask[i] = np.any(np.isin(markers, allowed_phases))
                
            elif filtering_mode == 'all':
                # Check if all samples are in allowed phase
                keep_mask[i] = np.all(np.isin(markers, allowed_phases))
                
            else:
                raise ValueError(f"Unknown filtering mode: {filtering_mode}")
        
        filtered_windows = windows[keep_mask]
        kept_indices = np.where(keep_mask)[0]
        
        return filtered_windows, kept_indices
    
    @staticmethod
    def segment_trial(
        data: np.ndarray,
        markers: np.ndarray,
        window_size: int,
        stride: int,
        allowed_phases: List[int],
        filtering_mode: str = 'majority',
        threshold: float = 0.5
    ) -> Tuple[np.ndarray, dict]:
        """
        Complete segmentation pipeline for a single trial.
        
        Args:
            data: Signal data, shape [n_channels, n_samples]
            markers: Phase markers, shape [n_samples]
            window_size: Window size in samples
            stride: Stride in samples
            allowed_phases: List of allowed phase markers
            filtering_mode: Window filtering strategy
            threshold: Threshold for filtering
            
        Returns:
            Tuple of:
            - windows: Filtered windows, shape [n_kept_windows, n_channels, window_size]
            - info: Dictionary with segmentation statistics
        """
        # Apply sliding window
        windows, window_markers = Segmenter.sliding_window(
            data, window_size, stride, markers
        )
        
        n_total_windows = len(windows)
        
        # Filter by phase
        if len(allowed_phases) > 0 and window_markers is not None:
            filtered_windows, kept_indices = Segmenter.filter_windows_by_phase(
                windows, window_markers, allowed_phases, filtering_mode, threshold
            )
        else:
            # Keep all windows
            filtered_windows = windows
            kept_indices = np.arange(len(windows))
        
        n_kept_windows = len(filtered_windows)
        n_removed_windows = n_total_windows - n_kept_windows
        
        info = {
            'n_total_windows': n_total_windows,
            'n_kept_windows': n_kept_windows,
            'n_removed_windows': n_removed_windows,
            'kept_indices': kept_indices
        }
        
        return filtered_windows, info