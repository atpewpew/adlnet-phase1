"""
Data augmentation transforms for EMG signals.
Implements channel masking and other augmentation techniques.
"""

import torch
import numpy as np
from typing import Optional, Tuple, List


class Compose:
    """Compose multiple transforms together."""
    
    def __init__(self, transforms: List):
        """
        Args:
            transforms: List of transform objects
        """
        self.transforms = transforms
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x


class ChannelMasking:
    """
    Randomly mask (zero out) channels during training.
    
    This is NOVEL TECHNIQUE supporting idea - forces model to not over-rely 
    on specific channels and improves robustness.
    """
    
    def __init__(
        self,
        mask_prob: float = 0.15,
        mask_value: float = 0.0,
        training: bool = True
    ):
        """
        Args:
            mask_prob: Probability of masking each channel
            mask_value: Value to use for masked channels (0.0 = zero out)
            training: Whether in training mode (only mask during training)
        """
        self.mask_prob = mask_prob
        self.mask_value = mask_value
        self.training = training
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply channel masking.
        
        Args:
            x: Input tensor of shape (n_channels, sequence_length)
            
        Returns:
            Masked tensor of same shape
        """
        if not self.training or self.mask_prob == 0.0:
            return x
        
        n_channels = x.shape[0]
        
        # Generate random mask for each channel
        mask = torch.rand(n_channels) > self.mask_prob  # True = keep, False = mask
        
        # Ensure at least one channel is NOT masked
        if not mask.any():
            # Randomly select one channel to keep
            keep_idx = torch.randint(0, n_channels, (1,))
            mask[keep_idx] = True
        
        # Convert boolean mask to float for arithmetic operations
        mask_float = mask.float().unsqueeze(-1)  # (n_channels, 1)
        
        # Apply mask
        # Where mask=1.0 (keep), use original value
        # Where mask=0.0 (masked), use mask_value
        x = x * mask_float + (1.0 - mask_float) * self.mask_value
        
        return x
    
    def train(self):
        """Set to training mode."""
        self.training = True
    
    def eval(self):
        """Set to evaluation mode."""
        self.training = False


class GaussianNoise:
    """Add Gaussian noise to the signal."""
    
    def __init__(
        self,
        noise_std: float = 0.01,
        training: bool = True
    ):
        """
        Args:
            noise_std: Standard deviation of noise (relative to signal)
            training: Whether in training mode
        """
        self.noise_std = noise_std
        self.training = training
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add Gaussian noise.
        
        Args:
            x: Input tensor of shape (n_channels, sequence_length)
            
        Returns:
            Noisy tensor of same shape
        """
        if not self.training or self.noise_std == 0.0:
            return x
        
        noise = torch.randn_like(x) * self.noise_std
        return x + noise
    
    def train(self):
        self.training = True
    
    def eval(self):
        self.training = False


class MagnitudeScaling:
    """Randomly scale the signal magnitude."""
    
    def __init__(
        self,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        training: bool = True
    ):
        """
        Args:
            scale_range: (min_scale, max_scale)
            training: Whether in training mode
        """
        self.scale_range = scale_range
        self.training = training
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply magnitude scaling.
        
        Args:
            x: Input tensor of shape (n_channels, sequence_length)
            
        Returns:
            Scaled tensor of same shape
        """
        if not self.training:
            return x
        
        scale = torch.empty(1).uniform_(*self.scale_range).item()
        return x * scale
    
    def train(self):
        self.training = True
    
    def eval(self):
        self.training = False


class TemporalShift:
    """
    Randomly shift the signal in time (with circular padding).
    """
    
    def __init__(
        self,
        max_shift: int = 10,
        training: bool = True
    ):
        """
        Args:
            max_shift: Maximum number of samples to shift
            training: Whether in training mode
        """
        self.max_shift = max_shift
        self.training = training
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply temporal shift.
        
        Args:
            x: Input tensor of shape (n_channels, sequence_length)
            
        Returns:
            Shifted tensor of same shape
        """
        if not self.training or self.max_shift == 0:
            return x
        
        shift = torch.randint(-self.max_shift, self.max_shift + 1, (1,)).item()
        return torch.roll(x, shifts=shift, dims=-1)
    
    def train(self):
        self.training = True
    
    def eval(self):
        self.training = False


def build_transforms(config: dict, training: bool = True):
    """
    Build transforms from configuration.
    
    Args:
        config: Augmentation configuration dictionary
        training: Whether building transforms for training
        
    Returns:
        Composed transform object or None
    """
    if not config.get('enabled', False):
        return None
    
    transforms_list = []
    
    # Channel Masking (NOVEL TECHNIQUE)
    if config.get('channel_masking', {}).get('enabled', False):
        transforms_list.append(
            ChannelMasking(
                mask_prob=config['channel_masking'].get('mask_prob', 0.15),
                training=training
            )
        )
    
    # Gaussian Noise
    if config.get('noise_injection', {}).get('enabled', False):
        transforms_list.append(
            GaussianNoise(
                noise_std=config['noise_injection'].get('noise_std', 0.01),
                training=training
            )
        )
    
    # Magnitude Scaling
    if config.get('magnitude_scaling', {}).get('enabled', False):
        transforms_list.append(
            MagnitudeScaling(
                scale_range=tuple(config['magnitude_scaling'].get('scale_range', [0.9, 1.1])),
                training=training
            )
        )
    
    # Temporal Shift
    if config.get('temporal_shift', {}).get('enabled', False):
        transforms_list.append(
            TemporalShift(
                max_shift=config['temporal_shift'].get('max_shift', 10),
                training=training
            )
        )
    
    if len(transforms_list) == 0:
        return None
    
    return Compose(transforms_list)