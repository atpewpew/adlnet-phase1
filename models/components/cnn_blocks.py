"""
1D CNN building blocks for time-domain EMG signal processing.
These extract local temporal features from the raw signal.
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple


class Conv1DBlock(nn.Module):
    """
    A single 1D convolutional block with:
    - Conv1D
    - Batch Normalization
    - Activation
    - Pooling (optional)
    - Dropout (optional)
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        padding: Optional[int] = None,
        pooling_size: int = 2,
        dropout: float = 0.3,
        activation: str = 'relu',
        batch_norm: bool = True,
        use_pooling: bool = True
    ):
        """
        Initialize Conv1D block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels (filters)
            kernel_size: Convolution kernel size
            stride: Convolution stride
            padding: Padding size (if None, uses 'same' padding)
            pooling_size: Max pooling kernel size
            dropout: Dropout probability
            activation: Activation function ('relu', 'gelu', 'elu')
            batch_norm: Whether to use batch normalization
            use_pooling: Whether to use max pooling
        """
        super().__init__()
        
        # Auto-compute padding for 'same' convolution
        if padding is None:
            padding = (kernel_size - 1) // 2
        
        # Convolution layer
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=not batch_norm  # No bias if using batch norm
        )
        
        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(out_channels) if batch_norm else nn.Identity()
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'elu':
            self.activation = nn.ELU(inplace=True)
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Pooling
        self.use_pooling = use_pooling
        if use_pooling:
            self.pool = nn.MaxPool1d(kernel_size=pooling_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, in_channels, sequence_length)
            
        Returns:
            Output tensor of shape (batch, out_channels, sequence_length')
        """
        x = self.conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)
        if self.use_pooling:
            x = self.pool(x)
        x = self.dropout(x)
        return x


class CNNEncoder(nn.Module):
    """
    Stack of Conv1D blocks for hierarchical feature extraction.
    Progressively reduces sequence length and increases feature dimensionality.
    """
    
    def __init__(
        self,
        in_channels: int,
        channels: List[int],
        kernel_sizes: List[int],
        pooling_sizes: List[int],
        dropout: float = 0.3,
        activation: str = 'relu',
        batch_norm: bool = True
    ):
        """
        Initialize CNN encoder.
        
        Args:
            in_channels: Number of input channels (e.g., 5 EMG channels)
            channels: List of output channels for each block [64, 128, 256]
            kernel_sizes: List of kernel sizes for each block [7, 5, 3]
            pooling_sizes: List of pooling sizes for each block [2, 2, 2]
            dropout: Dropout probability
            activation: Activation function
            batch_norm: Whether to use batch normalization
        """
        super().__init__()
        
        # Validate inputs
        n_blocks = len(channels)
        if len(kernel_sizes) != n_blocks:
            raise ValueError(f"kernel_sizes length ({len(kernel_sizes)}) must match channels length ({n_blocks})")
        if len(pooling_sizes) != n_blocks:
            raise ValueError(f"pooling_sizes length ({len(pooling_sizes)}) must match channels length ({n_blocks})")
        
        self.in_channels = in_channels
        self.out_channels = channels[-1]
        
        # Build blocks
        blocks = []
        current_channels = in_channels
        
        for i in range(n_blocks):
            blocks.append(
                Conv1DBlock(
                    in_channels=current_channels,
                    out_channels=channels[i],
                    kernel_size=kernel_sizes[i],
                    pooling_size=pooling_sizes[i],
                    dropout=dropout,
                    activation=activation,
                    batch_norm=batch_norm,
                    use_pooling=True
                )
            )
            current_channels = channels[i]
        
        self.blocks = nn.Sequential(*blocks)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, in_channels, sequence_length)
               e.g., (32, 5, 1000) for EMAHA-DB1
            
        Returns:
            Output tensor of shape (batch, out_channels, reduced_sequence_length)
               e.g., (32, 256, 125) after 3 blocks with pooling_size=2
        """
        return self.blocks(x)
    
    def get_output_length(self, input_length: int) -> int:
        """
        Calculate output sequence length given input length.
        
        Args:
            input_length: Input sequence length
            
        Returns:
            Output sequence length after all pooling operations
        """
        length = input_length
        for block in self.blocks:
            if block.use_pooling:
                length = length // block.pool.kernel_size
        return length


def test_cnn_encoder():
    """Test function to validate CNNEncoder."""
    print("Testing CNNEncoder...")
    
    # Create model
    model = CNNEncoder(
        in_channels=5,
        channels=[64, 128, 256],
        kernel_sizes=[7, 5, 3],
        pooling_sizes=[2, 2, 2],
        dropout=0.3,
        activation='relu'
    )
    
    # Test input (EMAHA-DB1 format)
    batch_size = 8
    n_channels = 5
    sequence_length = 1000
    
    x = torch.randn(batch_size, n_channels, sequence_length)
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    output = model(x)
    print(f"Output shape: {output.shape}")
    
    # Calculate expected output length
    expected_length = model.get_output_length(sequence_length)
    print(f"Expected output length: {expected_length}")
    print(f"Actual output length: {output.shape[2]}")
    
    assert output.shape[0] == batch_size
    assert output.shape[1] == 256  # Last channel size
    assert output.shape[2] == expected_length
    
    print("✓ CNNEncoder test passed!\n")


if __name__ == "__main__":
    test_cnn_encoder()