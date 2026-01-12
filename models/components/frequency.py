"""
Frequency-domain processing for EMG signals.
Implements STFT + 2D CNN for spectrogram analysis.

NOVEL TECHNIQUE 1: Multi-Modal (Time + Frequency)
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, List
import math


class STFTLayer(nn.Module):
    """
    Short-Time Fourier Transform layer.
    Converts time-domain signal to time-frequency representation (spectrogram).
    """
    
    def __init__(
        self,
        n_fft: int = 128,
        hop_length: Optional[int] = None,
        win_length: Optional[int] = None,
        window: str = 'hann',
        return_magnitude: bool = True,
        log_scale: bool = True
    ):
        """
        Initialize STFT layer.
        
        Args:
            n_fft: FFT size
            hop_length: Hop length (if None, uses n_fft // 4)
            win_length: Window length (if None, uses n_fft)
            window: Window function ('hann', 'hamming', 'blackman')
            return_magnitude: If True, return magnitude spectrogram
            log_scale: If True, apply log scaling to magnitude
        """
        super().__init__()
        
        self.n_fft = n_fft
        self.hop_length = hop_length or (n_fft // 4)
        self.win_length = win_length or n_fft
        self.return_magnitude = return_magnitude
        self.log_scale = log_scale
        
        # Create window
        if window == 'hann':
            window_tensor = torch.hann_window(self.win_length)
        elif window == 'hamming':
            window_tensor = torch.hamming_window(self.win_length)
        elif window == 'blackman':
            window_tensor = torch.blackman_window(self.win_length)
        else:
            raise ValueError(f"Unknown window type: {window}")
        
        # Register as buffer (moves with model to GPU)
        self.register_buffer('window', window_tensor)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute STFT.
        
        Args:
            x: Input tensor of shape (batch, n_channels, sequence_length)
            
        Returns:
            Spectrogram tensor of shape:
                - If return_magnitude: (batch, n_channels, freq_bins, time_frames)
                - Else: (batch, n_channels, freq_bins, time_frames, 2) [real, imag]
        """
        batch, n_channels, seq_len = x.shape
        
        # STFT expects (batch, sequence_length), so we need to process each channel
        spectrograms = []
        
        for ch in range(n_channels):
            # Extract channel: (batch, seq_len)
            ch_signal = x[:, ch, :]
            
            # Compute STFT: (batch, freq_bins, time_frames, 2)
            stft_result = torch.stft(
                ch_signal,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=True,
                normalized=False,
                onesided=True,
                return_complex=False
            )
            
            if self.return_magnitude:
                # Compute magnitude: sqrt(real^2 + imag^2)
                magnitude = torch.sqrt(stft_result[..., 0]**2 + stft_result[..., 1]**2 + 1e-8)
                
                if self.log_scale:
                    # Log scaling for better dynamic range
                    magnitude = torch.log(magnitude + 1e-8)
                
                spectrograms.append(magnitude)  # (batch, freq_bins, time_frames)
            else:
                spectrograms.append(stft_result)
        
        # Stack channels: (batch, n_channels, freq_bins, time_frames)
        if self.return_magnitude:
            output = torch.stack(spectrograms, dim=1)
        else:
            output = torch.stack(spectrograms, dim=1)
        
        return output
    
    def get_output_shape(self, input_length: int) -> Tuple[int, int]:
        """
        Calculate output spectrogram shape.
        
        Args:
            input_length: Input sequence length
            
        Returns:
            Tuple of (freq_bins, time_frames)
        """
        freq_bins = self.n_fft // 2 + 1
        time_frames = (input_length - self.win_length) // self.hop_length + 1
        return freq_bins, time_frames


class Conv2DBlock(nn.Module):
    """
    A single 2D convolutional block for spectrogram processing.
    Similar to Conv1DBlock but for 2D inputs.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        padding: Optional[Tuple[int, int]] = None,
        pooling_size: Tuple[int, int] = (2, 2),
        dropout: float = 0.3,
        activation: str = 'relu',
        batch_norm: bool = True,
        use_pooling: bool = True
    ):
        """
        Initialize Conv2D block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: 2D kernel size (height, width)
            stride: Stride
            padding: Padding (if None, uses 'same' padding)
            pooling_size: 2D pooling kernel size
            dropout: Dropout probability
            activation: Activation function
            batch_norm: Whether to use batch normalization
            use_pooling: Whether to use pooling
        """
        super().__init__()
        
        # Auto-compute padding for 'same' convolution
        if padding is None:
            padding = ((kernel_size[0] - 1) // 2, (kernel_size[1] - 1) // 2)
        
        # Convolution
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=not batch_norm
        )
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity()
        
        # Activation
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Pooling
        self.use_pooling = use_pooling
        if use_pooling:
            self.pool = nn.MaxPool2d(kernel_size=pooling_size)
        
        # Dropout
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch, in_channels, height, width)
            
        Returns:
            Output of shape (batch, out_channels, height', width')
        """
        x = self.conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)
        if self.use_pooling:
            x = self.pool(x)
        x = self.dropout(x)
        return x


class FrequencyEncoder(nn.Module):
    """
    Complete frequency-domain encoder.
    STFT -> 2D CNN for spectrogram processing.
    
    This is NOVEL TECHNIQUE 1: Multi-modal processing.
    """
    
    def __init__(
        self,
        n_channels: int,
        stft_n_fft: int = 128,
        stft_hop_length: Optional[int] = None,
        stft_win_length: Optional[int] = None,
        cnn_channels: List[int] = [64, 128, 256],
        cnn_kernel_sizes: Optional[List[Tuple[int, int]]] = None,
        cnn_pooling_sizes: Optional[List[Tuple[int, int]]] = None,
        dropout: float = 0.3,
        activation: str = 'relu',
        target_time_dim: Optional[int] = None
    ):
        """
        Initialize frequency encoder.
        
        Args:
            n_channels: Number of input EMG channels
            stft_n_fft: STFT FFT size
            stft_hop_length: STFT hop length
            stft_win_length: STFT window length
            cnn_channels: List of CNN output channels [64, 128, 256]
            cnn_kernel_sizes: List of 2D kernel sizes [(3,3), (3,3), (3,3)]
            cnn_pooling_sizes: List of 2D pooling sizes [(2,2), (2,2), (1,1)]
            dropout: Dropout probability
            activation: Activation function
            target_time_dim: Target time dimension for output (for matching time-domain)
        """
        super().__init__()
        
        self.n_channels = n_channels
        self.target_time_dim = target_time_dim
        
        # STFT layer
        self.stft = STFTLayer(
            n_fft=stft_n_fft,
            hop_length=stft_hop_length,
            win_length=stft_win_length,
            window='hann',
            return_magnitude=True,
            log_scale=True
        )
        
        # Default kernel and pooling sizes
        if cnn_kernel_sizes is None:
            cnn_kernel_sizes = [(3, 3)] * len(cnn_channels)
        if cnn_pooling_sizes is None:
            cnn_pooling_sizes = [(2, 2)] * len(cnn_channels)
        
        # Build 2D CNN blocks
        blocks = []
        current_channels = n_channels
        
        for i in range(len(cnn_channels)):
            blocks.append(
                Conv2DBlock(
                    in_channels=current_channels,
                    out_channels=cnn_channels[i],
                    kernel_size=cnn_kernel_sizes[i],
                    pooling_size=cnn_pooling_sizes[i],
                    dropout=dropout,
                    activation=activation,
                    use_pooling=True
                )
            )
            current_channels = cnn_channels[i]
        
        self.cnn = nn.Sequential(*blocks)
        self.out_channels = cnn_channels[-1]
        
        # Adaptive pooling to match target time dimension
        if target_time_dim is not None:
            self.adaptive_pool = nn.AdaptiveAvgPool2d((1, target_time_dim))
        else:
            self.adaptive_pool = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Time-domain input of shape (batch, n_channels, sequence_length)
            
        Returns:
            Frequency features of shape (batch, out_channels, time_dim)
        """
        # Compute STFT: (batch, n_channels, freq_bins, time_frames)
        spec = self.stft(x)
        
        # Process with 2D CNN: (batch, out_channels, freq_bins', time_frames')
        features = self.cnn(spec)
        
        # Adaptive pooling if needed
        if self.adaptive_pool is not None:
            features = self.adaptive_pool(features)  # (batch, out_channels, 1, target_time_dim)
            features = features.squeeze(2)  # (batch, out_channels, target_time_dim)
        else:
            # Global average pooling over frequency dimension
            features = features.mean(dim=2)  # (batch, out_channels, time_frames')
        
        return features
    
    def get_output_shape(self, input_length: int) -> Tuple[int, int]:
        """
        Calculate output shape.
        
        Args:
            input_length: Input sequence length
            
        Returns:
            Tuple of (out_channels, time_dim)
        """
        if self.target_time_dim is not None:
            return self.out_channels, self.target_time_dim
        else:
            # Need to trace through STFT and CNN to get exact size
            # For now, return approximate
            freq_bins, time_frames = self.stft.get_output_shape(input_length)
            # After CNN pooling, this gets reduced
            # This is approximate - actual size determined by forward pass
            return self.out_channels, time_frames // 4


def test_frequency_encoder():
    """Test FrequencyEncoder."""
    print("Testing FrequencyEncoder...")
    
    # Configuration
    n_channels = 5
    sequence_length = 1000
    batch_size = 4
    
    # Create encoder
    encoder = FrequencyEncoder(
        n_channels=n_channels,
        stft_n_fft=128,
        stft_hop_length=32,
        cnn_channels=[64, 128, 256],
        cnn_kernel_sizes=[(3, 3), (3, 3), (3, 3)],
        cnn_pooling_sizes=[(2, 2), (2, 2), (1, 1)],
        target_time_dim=125  # Match time-domain CNN output
    )
    
    # Test input
    x = torch.randn(batch_size, n_channels, sequence_length)
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    output = encoder(x)
    print(f"Output shape: {output.shape}")
    
    assert output.shape[0] == batch_size
    assert output.shape[1] == 256
    assert output.shape[2] == 125
    
    print("✓ FrequencyEncoder test passed!\n")


if __name__ == "__main__":
    test_frequency_encoder()