"""
Multi-scale temporal feature extraction.
Implements Inception-style parallel convolutions with different kernel sizes.

NOVEL TECHNIQUE 3: Multi-Scale Temporal Processing
"""

import torch
import torch.nn as nn
from typing import List, Optional


class InceptionBlock(nn.Module):
    """
    Inception-style block with parallel convolutions of different kernel sizes.
    Captures features at multiple temporal scales simultaneously.
    
    This is NOVEL TECHNIQUE 3 in our architecture.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: List[int] = [3, 7, 11],
        activation: str = 'relu',
        batch_norm: bool = True,
        use_residual: bool = False
    ):
        """
        Initialize Inception block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels (per branch)
            kernel_sizes: List of kernel sizes for parallel branches
            activation: Activation function
            batch_norm: Whether to use batch normalization
            use_residual: Whether to add residual connection
        """
        super().__init__()
        
        self.kernel_sizes = kernel_sizes
        self.use_residual = use_residual
        self.out_channels = out_channels
        # Create parallel branches
        self.branches = nn.ModuleList()
        
        for kernel_size in kernel_sizes:
            # Each branch: Conv -> BN -> Activation
            padding = (kernel_size - 1) // 2  # Same padding
            
            branch = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=not batch_norm
                ),
                nn.BatchNorm1d(out_channels) if batch_norm else nn.Identity(),
                nn.ReLU(inplace=True) if activation == 'relu' else nn.GELU()
            )
            self.branches.append(branch)
        
        # Pooling branch (optional)
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm1d(out_channels) if batch_norm else nn.Identity(),
            nn.ReLU(inplace=True) if activation == 'relu' else nn.GELU()
        )
        
        # Total output channels: (len(kernel_sizes) + 1) * out_channels
        total_out = (len(kernel_sizes) + 1) * out_channels
        
        # 1x1 convolution to reduce dimension back to out_channels
        self.reduction = nn.Conv1d(total_out, out_channels, kernel_size=1)
        
        # Residual connection
        if use_residual and in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        elif use_residual:
            self.residual_conv = nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, in_channels, sequence_length)
            
        Returns:
            Output tensor of shape (batch, out_channels, sequence_length)
        """
        # Process through parallel branches
        branch_outputs = [branch(x) for branch in self.branches]
        
        # Add pooling branch
        branch_outputs.append(self.pool_branch(x))
        
        # Concatenate all branches
        concatenated = torch.cat(branch_outputs, dim=1)
        
        # Reduce dimension
        output = self.reduction(concatenated)
        
        # Add residual if enabled
        if self.use_residual:
            output = output + self.residual_conv(x)
        
        return output


class DilatedConvBlock(nn.Module):
    """
    Alternative to Inception: Use dilated convolutions for multi-scale.
    Different dilation rates capture different temporal receptive fields.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation_rates: List[int] = [1, 2, 4, 8],
        activation: str = 'relu',
        batch_norm: bool = True
    ):
        """
        Initialize dilated conv block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels (per branch)
            kernel_size: Base kernel size
            dilation_rates: List of dilation rates
            activation: Activation function
            batch_norm: Whether to use batch normalization
        """
        super().__init__()
        self.out_channels = out_channels
        self.branches = nn.ModuleList()
        
        for dilation in dilation_rates:
            padding = ((kernel_size - 1) * dilation) // 2
            
            branch = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=padding,
                    bias=not batch_norm
                ),
                nn.BatchNorm1d(out_channels) if batch_norm else nn.Identity(),
                nn.ReLU(inplace=True) if activation == 'relu' else nn.GELU()
            )
            self.branches.append(branch)
        
        # Reduce concatenated output
        total_out = len(dilation_rates) * out_channels
        self.reduction = nn.Conv1d(total_out, out_channels, kernel_size=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, in_channels, sequence_length)
            
        Returns:
            Output tensor of shape (batch, out_channels, sequence_length)
        """
        # Process through parallel branches
        branch_outputs = [branch(x) for branch in self.branches]
        
        # Concatenate
        concatenated = torch.cat(branch_outputs, dim=1)
        
        # Reduce
        output = self.reduction(concatenated)
        
        return output


class MultiScaleCNN(nn.Module):
    """
    CNN with multi-scale blocks.
    Can use either Inception or Dilated convolutions.
    """
    
    def __init__(
        self,
        in_channels: int,
        channels: List[int],
        kernel_sizes: List[int] = [3, 7, 11],
        pooling_sizes: List[int] = [2, 2, 2],
        multi_scale_type: str = 'inception',  # 'inception' or 'dilated'
        dropout: float = 0.3,
        activation: str = 'relu',
        use_first_block_only: bool = True  # Apply multi-scale only to first block
    ):
        """
        Initialize multi-scale CNN.
        
        Args:
            in_channels: Number of input channels
            channels: List of output channels per block
            kernel_sizes: Kernel sizes for Inception or base size for Dilated
            pooling_sizes: Pooling sizes for each block
            multi_scale_type: 'inception' or 'dilated'
            dropout: Dropout probability
            activation: Activation function
            use_first_block_only: If True, only first block uses multi-scale
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = channels[-1]
        blocks = []
        current_channels = in_channels
        
        for i, out_ch in enumerate(channels):
            # Decide if this block should be multi-scale
            if use_first_block_only and i == 0:
                use_multi_scale = True
            elif not use_first_block_only:
                use_multi_scale = True
            else:
                use_multi_scale = False
            
            if use_multi_scale:
                # Multi-scale block
                if multi_scale_type == 'inception':
                    block = InceptionBlock(
                        in_channels=current_channels,
                        out_channels=out_ch,
                        kernel_sizes=kernel_sizes,
                        activation=activation,
                        use_residual=False
                    )
                else:  # dilated
                    block = DilatedConvBlock(
                        in_channels=current_channels,
                        out_channels=out_ch,
                        kernel_size=3,
                        dilation_rates=[1, 2, 4, 8],
                        activation=activation
                    )
                
                blocks.append(block)
                
                # Add pooling and dropout separately
                if pooling_sizes[i] > 1:
                    blocks.append(nn.MaxPool1d(kernel_size=pooling_sizes[i]))
                if dropout > 0:
                    blocks.append(nn.Dropout(dropout))
                
            else:
                # Standard conv block
                from .cnn_blocks import Conv1DBlock
                block = Conv1DBlock(
                    in_channels=current_channels,
                    out_channels=out_ch,
                    kernel_size=5,
                    pooling_size=pooling_sizes[i],
                    dropout=dropout,
                    activation=activation
                )
                blocks.append(block)
            
            current_channels = out_ch
        
        self.blocks = nn.Sequential(*blocks)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.blocks(x)


def test_multi_scale():
    """Test multi-scale modules."""
    print("Testing Multi-Scale Modules...")
    
    # Test 1: InceptionBlock
    print("\n[Test 1] InceptionBlock")
    inception = InceptionBlock(
        in_channels=5,
        out_channels=64,
        kernel_sizes=[3, 7, 11]
    )
    x = torch.randn(4, 5, 1000)
    out = inception(x)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    assert out.shape == (4, 64, 1000)
    print("  ✓")
    
    # Test 2: DilatedConvBlock
    print("\n[Test 2] DilatedConvBlock")
    dilated = DilatedConvBlock(
        in_channels=5,
        out_channels=64,
        dilation_rates=[1, 2, 4, 8]
    )
    out = dilated(x)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    assert out.shape == (4, 64, 1000)
    print("  ✓")
    
    # Test 3: MultiScaleCNN
    print("\n[Test 3] MultiScaleCNN")
    multi_cnn = MultiScaleCNN(
        in_channels=5,
        channels=[64, 128, 256],
        kernel_sizes=[3, 7, 11],
        pooling_sizes=[2, 2, 2],
        multi_scale_type='inception',
        use_first_block_only=True
    )
    out = multi_cnn(x)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    assert out.shape[0] == 4
    assert out.shape[1] == 256
    print("  ✓")
    
    print("\n✓ All multi-scale tests passed!\n")


if __name__ == "__main__":
    test_multi_scale()