"""
Signal processing utilities for EMG preprocessing.
Includes filtering and wavelet denoising with NaN safeguards.
"""

import numpy as np
from scipy import signal
import pywt
from typing import Tuple, Optional
import warnings
import logging

logger = logging.getLogger(__name__)


class SignalProcessor:
    """
    EMG signal processing utilities.
    
    Provides methods for:
    - Bandpass filtering
    - Wavelet denoising (with NaN safeguards)
    - Signal quality checks
    """
    
    @staticmethod
    def bandpass_filter(
        data: np.ndarray,
        sampling_rate: int,
        lowcut: float,
        highcut: float,
        order: int = 4
    ) -> np.ndarray:
        """
        Apply Butterworth bandpass filter to EMG signal.
        
        Uses zero-phase filtering (filtfilt) to avoid phase distortion.
        
        Args:
            data: Input signal, shape [n_samples] or [n_channels, n_samples]
            sampling_rate: Sampling rate in Hz
            lowcut: Low cutoff frequency in Hz
            highcut: High cutoff frequency in Hz
            order: Filter order (default: 4)
            
        Returns:
            Filtered signal with same shape as input
        """
        nyquist = sampling_rate / 2
        low = lowcut / nyquist
        high = highcut / nyquist
        
        # Validate frequency range
        if low <= 0 or high >= 1:
            raise ValueError(
                f"Invalid frequency range: {lowcut}-{highcut} Hz "
                f"for sampling rate {sampling_rate} Hz"
            )
        
        # Design Butterworth filter
        b, a = signal.butter(order, [low, high], btype='band')
        
        # Apply zero-phase filtering
        if data.ndim == 1:
            # Single channel
            filtered = signal.filtfilt(b, a, data)
        else:
            # Multi-channel: filter each channel independently
            filtered = np.zeros_like(data)
            for ch in range(data.shape[0]):
                filtered[ch] = signal.filtfilt(b, a, data[ch])
        
        return filtered
    
    @staticmethod
    def wavelet_denoise(
        data: np.ndarray,
        wavelet: str = 'sym8',
        level: int = 5,
        threshold_mode: str = 'soft',
        threshold_method: str = 'universal'
    ) -> np.ndarray:
        """
        Apply wavelet denoising to EMG signal with NaN safeguards.
        
        Uses discrete wavelet transform (DWT) with thresholding.
        Includes robust handling of edge cases that cause NaN values.
        
        Args:
            data: Input signal, shape [n_samples] or [n_channels, n_samples]
            wavelet: Wavelet family (e.g., 'sym8', 'db4', 'coif5')
            level: Decomposition level
            threshold_mode: 'soft' or 'hard' thresholding
            threshold_method: Threshold selection method
                - 'universal': σ * sqrt(2 * log(n))
                - 'minimax': Minimax threshold
                - 'sqtwolog': sqrt(2 * log(n))
                
        Returns:
            Denoised signal with same shape as input
        """
        
        def _safe_soft_threshold(coeffs: np.ndarray, threshold: float) -> np.ndarray:
            """
            Safe soft thresholding that prevents NaN from division by zero.
            
            Standard soft threshold: sign(x) * max(|x| - threshold, 0)
            This avoids the division in PyWavelet's implementation.
            """
            magnitude = np.abs(coeffs)
            # Compute: sign(x) * max(|x| - threshold, 0)
            thresholded = np.sign(coeffs) * np.maximum(magnitude - threshold, 0)
            return thresholded
        
        def _denoise_single_channel(signal_1d: np.ndarray) -> np.ndarray:
            """Denoise single channel with NaN safeguards."""
            
            # Check for flat or near-zero signal
            signal_std = np.std(signal_1d)
            if signal_std < 1e-10:
                logger.warning(
                    f"Signal has very low variance (std={signal_std:.2e}), "
                    "skipping wavelet denoising"
                )
                return signal_1d.copy()
            
            # Check for NaN or Inf in input
            if np.any(np.isnan(signal_1d)) or np.any(np.isinf(signal_1d)):
                logger.warning("Input signal contains NaN or Inf, skipping wavelet denoising")
                return signal_1d.copy()
            
            try:
                # Perform wavelet decomposition
                coeffs = pywt.wavedec(signal_1d, wavelet, level=level)
                
                # Estimate noise standard deviation from detail coefficients at finest scale
                # Use MAD (Median Absolute Deviation) estimator
                detail_coeffs = coeffs[-1]
                if len(detail_coeffs) == 0:
                    logger.warning("Empty detail coefficients, skipping denoising")
                    return signal_1d.copy()
                
                mad = np.median(np.abs(detail_coeffs))
                sigma = mad / 0.6745
                
                # If sigma is too small, skip denoising
                if sigma < 1e-10:
                    logger.warning(
                        f"Estimated noise level too low (σ={sigma:.2e}), "
                        "skipping wavelet denoising"
                    )
                    return signal_1d.copy()
                
                # Calculate threshold based on method
                n = len(signal_1d)
                if threshold_method == 'universal':
                    threshold = sigma * np.sqrt(2 * np.log(n))
                elif threshold_method == 'sqtwolog':
                    threshold = sigma * np.sqrt(2 * np.log(n))
                elif threshold_method == 'minimax':
                    # Minimax threshold (approximation)
                    if n > 32:
                        threshold = sigma * (0.3936 + 0.1829 * np.log2(n))
                    else:
                        threshold = 0
                else:
                    raise ValueError(f"Unknown threshold method: {threshold_method}")
                
                # Apply thresholding to detail coefficients
                coeffs_thresh = [coeffs[0]]  # Keep approximation coefficients
                
                for coeff in coeffs[1:]:
                    if threshold_mode == 'soft':
                        # Use safe soft thresholding
                        coeffs_thresh.append(_safe_soft_threshold(coeff, threshold))
                    elif threshold_mode == 'hard':
                        # Hard thresholding is safe (no division)
                        coeffs_thresh.append(pywt.threshold(coeff, threshold, mode='hard'))
                    else:
                        raise ValueError(f"Unknown threshold mode: {threshold_mode}")
                
                # Reconstruct signal
                denoised = pywt.waverec(coeffs_thresh, wavelet)
                
                # Handle length mismatch due to DWT
                if len(denoised) > len(signal_1d):
                    denoised = denoised[:len(signal_1d)]
                elif len(denoised) < len(signal_1d):
                    denoised = np.pad(denoised, (0, len(signal_1d) - len(denoised)), mode='edge')
                
                # Final NaN check
                if np.any(np.isnan(denoised)) or np.any(np.isinf(denoised)):
                    logger.warning("Wavelet denoising produced NaN/Inf, returning original signal")
                    return signal_1d.copy()
                
                return denoised
                
            except Exception as e:
                logger.warning(f"Wavelet denoising failed: {e}, returning original signal")
                return signal_1d.copy()
        
        # Process signal
        if data.ndim == 1:
            # Single channel
            denoised = _denoise_single_channel(data)
        else:
            # Multi-channel: denoise each channel independently
            denoised = np.zeros_like(data)
            for ch in range(data.shape[0]):
                denoised[ch] = _denoise_single_channel(data[ch])
        
        return denoised
    
    @staticmethod
    def check_signal_quality(
        data: np.ndarray,
        sampling_rate: int,
        saturation_threshold: float = 0.95
    ) -> dict:
        """
        Check EMG signal quality and detect potential issues.
        
        Args:
            data: Input signal, shape [n_samples] or [n_channels, n_samples]
            sampling_rate: Sampling rate in Hz
            saturation_threshold: Threshold for saturation detection (0-1)
            
        Returns:
            Dictionary with quality metrics
        """
        if data.ndim == 1:
            data = data[np.newaxis, :]
        
        n_channels, n_samples = data.shape
        
        quality = {
            'n_channels': n_channels,
            'n_samples': n_samples,
            'duration_sec': n_samples / sampling_rate,
            'channels': {}
        }
        
        for ch in range(n_channels):
            ch_data = data[ch]
            
            # Detect saturation
            data_range = np.ptp(ch_data)  # Peak-to-peak
            max_val = np.max(np.abs(ch_data))
            is_saturated = (max_val / (data_range + 1e-10)) > saturation_threshold
            
            # Detect flat signal
            is_flat = np.std(ch_data) < 1e-6
            
            # Detect dropouts (consecutive zeros)
            zero_runs = np.diff(np.where(np.abs(ch_data) < 1e-10)[0])
            max_zero_run = np.max(zero_runs) if len(zero_runs) > 0 else 0
            
            # Check for NaN/Inf
            has_nan = np.any(np.isnan(ch_data))
            has_inf = np.any(np.isinf(ch_data))
            
            # SNR estimate (simplified)
            if not (has_nan or has_inf or is_flat):
                try:
                    f, psd = signal.welch(ch_data, sampling_rate, nperseg=min(256, n_samples))
                    signal_band = (f >= 20) & (f <= 250)  # Typical EMG band
                    noise_band = (f >= 300) & (f <= sampling_rate/2 - 50)
                    snr_db = 10 * np.log10(
                        np.mean(psd[signal_band]) / (np.mean(psd[noise_band]) + 1e-10)
                    )
                except:
                    snr_db = np.nan
            else:
                snr_db = np.nan
            
            quality['channels'][f'ch_{ch+1}'] = {
                'mean': float(np.mean(ch_data)) if not has_nan else np.nan,
                'std': float(np.std(ch_data)) if not has_nan else np.nan,
                'min': float(np.min(ch_data)) if not has_nan else np.nan,
                'max': float(np.max(ch_data)) if not has_nan else np.nan,
                'range': float(data_range),
                'is_saturated': bool(is_saturated),
                'is_flat': bool(is_flat),
                'has_nan': bool(has_nan),
                'has_inf': bool(has_inf),
                'max_zero_run': int(max_zero_run),
                'snr_db': float(snr_db) if not np.isnan(snr_db) else None
            }
        
        return quality
    
    @staticmethod
    def preprocess_signal(
        data: np.ndarray,
        sampling_rate: int,
        apply_bandpass: bool = True,
        bandpass_low: float = 20.0,
        bandpass_high: float = 450.0,
        bandpass_order: int = 4,
        apply_wavelet: bool = True,
        wavelet_name: str = 'sym8',
        wavelet_level: int = 5,
        wavelet_threshold_mode: str = 'soft',
        wavelet_threshold_method: str = 'universal',
        validate: bool = True
    ) -> np.ndarray:
        """
        Complete preprocessing pipeline for EMG signal with validation.
        
        Args:
            data: Input signal, shape [n_channels, n_samples]
            sampling_rate: Sampling rate in Hz
            apply_bandpass: Whether to apply bandpass filtering
            bandpass_low: Low cutoff frequency
            bandpass_high: High cutoff frequency
            bandpass_order: Filter order
            apply_wavelet: Whether to apply wavelet denoising
            wavelet_name: Wavelet family
            wavelet_level: Decomposition level
            wavelet_threshold_mode: Thresholding mode
            wavelet_threshold_method: Threshold selection method
            validate: Whether to validate output for NaN/Inf
            
        Returns:
            Preprocessed signal
        """
        processed = data.copy()
        
        # Input validation
        if validate:
            if np.any(np.isnan(processed)) or np.any(np.isinf(processed)):
                logger.warning("Input data contains NaN/Inf values")
                # Replace NaN/Inf with zeros
                processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Step 1: Bandpass filtering
        if apply_bandpass:
            try:
                processed = SignalProcessor.bandpass_filter(
                    processed,
                    sampling_rate,
                    bandpass_low,
                    bandpass_high,
                    bandpass_order
                )
                
                if validate and (np.any(np.isnan(processed)) or np.any(np.isinf(processed))):
                    logger.error("Bandpass filtering produced NaN/Inf values")
                    return data.copy()  # Return original
                    
            except Exception as e:
                logger.error(f"Bandpass filtering failed: {e}")
                return data.copy()
        
        # Step 2: Wavelet denoising
        if apply_wavelet:
            try:
                processed = SignalProcessor.wavelet_denoise(
                    processed,
                    wavelet_name,
                    wavelet_level,
                    wavelet_threshold_mode,
                    wavelet_threshold_method
                )
                
                if validate and (np.any(np.isnan(processed)) or np.any(np.isinf(processed))):
                    logger.error("Wavelet denoising produced NaN/Inf values")
                    # Return bandpass filtered version if available
                    if apply_bandpass:
                        processed = SignalProcessor.bandpass_filter(
                            data,
                            sampling_rate,
                            bandpass_low,
                            bandpass_high,
                            bandpass_order
                        )
                    else:
                        processed = data.copy()
                        
            except Exception as e:
                logger.error(f"Wavelet denoising failed: {e}")
        
        return processed