"""
Attention mechanisms for EMG signals.
Implements Squeeze-and-Excitation (SE) blocks for channel-wise attention.

NOVEL TECHNIQUE 2: Spatial Attention
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention.
    
    Learns to reweight channels based on their importance for the current input.
    This is NOVEL TECHNIQUE 2 in our architecture.
    """
    
    def __init__(
        self,
        channels: int,
        reduction_ratio: int = 16,
        activation: str = 'relu'
    ):
        """
        Initialize SE block.
        
        Args:
            channels: Number of input channels
            reduction_ratio: Channel reduction ratio for bottleneck
            activation: Activation function in bottleneck
        """
        super().__init__()
        
        reduced_channels = max(channels // reduction_ratio, 1)
        
        # Squeeze: Global average pooling
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        
        # Excitation: Two FC layers
        self.excitation = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True) if activation == 'relu' else nn.GELU(),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, channels, sequence_length)
            
        Returns:
            Output tensor of same shape with reweighted channels
        """
        batch, channels, length = x.shape
        
        # Squeeze: (batch, channels, length) -> (batch, channels, 1)
        squeezed = self.squeeze(x)  # Global avg pool
        
        # (batch, channels, 1) -> (batch, channels)
        squeezed = squeezed.view(batch, channels)
        
        # Excitation: (batch, channels) -> (batch, channels)
        attention_weights = self.excitation(squeezed)
        
        # (batch, channels) -> (batch, channels, 1)
        attention_weights = attention_weights.view(batch, channels, 1)
        
        # Scale: Reweight channels
        x = x * attention_weights
        
        return x


class ChannelAttention(nn.Module):
    """
    Input-level channel attention for EMG signals.
    
    Applies attention directly to input channels to determine which
    muscles/sensors are most relevant.
    """
    
    def __init__(
        self,
        n_channels: int,
        reduction_ratio: int = 4
    ):
        """
        Initialize channel attention.
        
        Args:
            n_channels: Number of EMG channels
            reduction_ratio: Reduction ratio for attention network
        """
        super().__init__()
        
        hidden_dim = max(n_channels // reduction_ratio, 1)
        
        self.attention_net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # Global pooling
            nn.Flatten(),
            nn.Linear(n_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, n_channels),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, n_channels, sequence_length)
            
        Returns:
            Tuple of (attended_x, attention_weights)
                - attended_x: Reweighted input, same shape as x
                - attention_weights: Channel weights of shape (batch, n_channels)
        """
        # Compute attention weights
        weights = self.attention_net(x)  # (batch, n_channels)
        
        # Apply weights
        weights_expanded = weights.unsqueeze(-1)  # (batch, n_channels, 1)
        attended_x = x * weights_expanded
        
        return attended_x, weights


class SpatialAttentionWrapper(nn.Module):
    """
    Wrapper to add SE blocks to a CNN encoder at specified locations.
    Compatible with CNNEncoder, MultiScaleCNN, and other encoder types.
    """
    
    def __init__(
        self,
        cnn_encoder: nn.Module,
        se_reduction_ratio: int = 16,
        location: str = 'all'  # 'all', 'end', or 'input'
    ):
        """
        Initialize spatial attention wrapper.
        
        Args:
            cnn_encoder: CNNEncoder or MultiScaleCNN instance
            se_reduction_ratio: Reduction ratio for SE blocks
            location: Where to insert SE blocks
                - 'all': After every conv block
                - 'end': Only after the last conv block
                - 'input': Only at the input level
        """
        super().__init__()
        
        self.location = location
        self.cnn_encoder = cnn_encoder
        
        if location == 'input':
            # Add attention at input
            in_channels = self._get_in_channels(cnn_encoder)
            self.input_attention = ChannelAttention(
                n_channels=in_channels,
                reduction_ratio=4
            )
        elif location in ['all', 'end']:
            # Add SE blocks to CNN blocks
            se_blocks = []
            
            # Extract blocks from encoder
            blocks = self._get_blocks(cnn_encoder)
            
            for i, block in enumerate(blocks):
                if location == 'all' or (location == 'end' and i == len(blocks) - 1):
                    # Try to get output channels from block
                    out_channels = self._get_block_output_channels(block)
                    
                    if out_channels is not None:
                        se_blocks.append(
                            SqueezeExcitation(
                                channels=out_channels,
                                reduction_ratio=se_reduction_ratio
                            )
                        )
                    else:
                        se_blocks.append(nn.Identity())
                else:
                    se_blocks.append(nn.Identity())
            
            self.se_blocks = nn.ModuleList(se_blocks)
    
    def _get_in_channels(self, encoder: nn.Module) -> int:
        """Get input channels from encoder."""
        if hasattr(encoder, 'in_channels'):
            return encoder.in_channels
        elif hasattr(encoder, 'n_channels'):
            return encoder.n_channels
        else:
            raise AttributeError("Cannot determine input channels from encoder")
    
    def _get_blocks(self, encoder: nn.Module):
        """Get blocks from encoder."""
        if hasattr(encoder, 'blocks'):
            if isinstance(encoder.blocks, nn.Sequential):
                return list(encoder.blocks)
            else:
                return encoder.blocks
        else:
            return list(encoder.children())
    
    def _get_block_output_channels(self, block: nn.Module) -> Optional[int]:
        """
        Extract output channels from a block.
        
        Args:
            block: CNN block
            
        Returns:
            Number of output channels or None
        """
        # Try different attribute names
        if hasattr(block, 'out_channels'):
            return block.out_channels
        elif hasattr(block, 'conv') and hasattr(block.conv, 'out_channels'):
            return block.conv.out_channels
        elif isinstance(block, nn.Conv1d):
            return block.out_channels
        elif isinstance(block, nn.Sequential):
            # Look for conv layer in sequential
            for module in block:
                if isinstance(module, nn.Conv1d):
                    return module.out_channels
                elif hasattr(module, 'out_channels'):
                    return module.out_channels
        
        # Unable to determine
        return None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with spatial attention.
        
        Args:
            x: Input tensor of shape (batch, in_channels, sequence_length)
            
        Returns:
            Output tensor of shape (batch, out_channels, reduced_length)
        """
        if self.location == 'input':
            # Apply input-level attention
            x, _ = self.input_attention(x)
            # Then pass through CNN
            x = self.cnn_encoder(x)
        else:
            # Apply SE blocks after each CNN block
            blocks = self._get_blocks(self.cnn_encoder)
            
            for cnn_block, se_block in zip(blocks, self.se_blocks):
                x = cnn_block(x)
                x = se_block(x)
        
        return x


def test_attention():
    """Test attention modules."""
    print("Testing Attention Modules...")
    
    # Test 1: SqueezeExcitation
    print("\n[Test 1] SqueezeExcitation")
    se = SqueezeExcitation(channels=128, reduction_ratio=16)
    x = torch.randn(4, 128, 256)
    out = se(x)
    assert out.shape == x.shape
    print(f"  Input: {x.shape}, Output: {out.shape} ✓")
    
    # Test 2: ChannelAttention
    print("\n[Test 2] ChannelAttention")
    ca = ChannelAttention(n_channels=5)
    x = torch.randn(4, 5, 1000)
    out, weights = ca(x)
    assert out.shape == x.shape
    assert weights.shape == (4, 5)
    print(f"  Input: {x.shape}")
    print(f"  Output: {out.shape}")
    print(f"  Weights: {weights.shape}")
    print(f"  Sample weights: {weights[0].detach().numpy()}")
    print("  ✓")
    
    print("\n✓ All attention tests passed!\n")


if __name__ == "__main__":
    test_attention()