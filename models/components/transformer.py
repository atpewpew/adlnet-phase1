"""
Transformer encoder for temporal modeling of EMG features.
Captures long-range dependencies in the feature sequence.
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer.
    Can be either sinusoidal (fixed) or learned.
    """
    
    def __init__(
        self,
        d_model: int,
        max_len: int = 5000,
        dropout: float = 0.1,
        learnable: bool = True
    ):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Model dimension
            max_len: Maximum sequence length
            dropout: Dropout probability
            learnable: If True, use learnable embeddings; else sinusoidal
        """
        super().__init__()
        
        self.dropout = nn.Dropout(p=dropout)
        self.learnable = learnable
        
        if learnable:
            # Learnable positional embeddings
            self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model))
        else:
            # Fixed sinusoidal positional encoding
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0)  # (1, max_len, d_model)
            self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            
        Returns:
            Tensor with positional encoding added, same shape as input
        """
        seq_len = x.size(1)
        
        if self.learnable:
            x = x + self.pos_embedding[:, :seq_len, :]
        else:
            x = x + self.pe[:, :seq_len, :]
        
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """
    Transformer encoder for sequence modeling.
    
    Uses standard PyTorch TransformerEncoder with optional [CLS] token.
    """
    
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        activation: str = 'gelu',
        use_cls_token: bool = True,
        max_seq_len: int = 1000,
        positional_encoding_type: str = 'learnable'
    ):
        """
        Initialize transformer encoder.
        
        Args:
            d_model: Model dimension (must match input feature dimension)
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout probability
            activation: Activation function ('relu' or 'gelu')
            use_cls_token: Whether to prepend a [CLS] token
            max_seq_len: Maximum sequence length (for positional encoding)
            positional_encoding_type: 'learnable' or 'sinusoidal'
        """
        super().__init__()
        
        self.d_model = d_model
        self.use_cls_token = use_cls_token
        
        # CLS token (learnable)
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            d_model=d_model,
            max_len=max_seq_len + (1 if use_cls_token else 0),
            dropout=dropout,
            learnable=(positional_encoding_type == 'learnable')
        )
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,  # (batch, seq, feature) format
            norm_first=False
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )
        
    def forward(self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through transformer.
        
        Args:
            x: Input tensor of shape (batch, channels, seq_len)
               where channels = d_model
            src_key_padding_mask: Optional mask of shape (batch, seq_len)
                                  True values are ignored in attention
            
        Returns:
            Output tensor of shape (batch, channels, seq_len)
            If use_cls_token=True, seq_len is increased by 1
        """
        # Transpose from (batch, channels, seq_len) to (batch, seq_len, channels)
        x = x.transpose(1, 2)  # (batch, seq_len, d_model)
        
        batch_size, seq_len, _ = x.shape
        
        # Add CLS token if enabled
        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (batch, 1, d_model)
            x = torch.cat([cls_tokens, x], dim=1)  # (batch, seq_len+1, d_model)
            
            # Update mask if provided
            if src_key_padding_mask is not None:
                # Prepend False for CLS token (don't mask it)
                cls_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=x.device)
                src_key_padding_mask = torch.cat([cls_mask, src_key_padding_mask], dim=1)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Pass through transformer
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        
        # Transpose back to (batch, d_model, seq_len)
        x = x.transpose(1, 2)  # (batch, d_model, seq_len+1 if CLS else seq_len)
        
        return x


def test_transformer():
    """Test TransformerEncoder."""
    print("Testing TransformerEncoder...")
    
    # Configuration
    d_model = 256
    seq_len = 125
    batch_size = 4
    
    # Test 1: With CLS token
    print("\n[Test 1] With CLS token")
    transformer = TransformerEncoder(
        d_model=d_model,
        nhead=8,
        num_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        use_cls_token=True,
        positional_encoding_type='learnable'
    )
    
    x = torch.randn(batch_size, d_model, seq_len)
    print(f"  Input: {x.shape}")
    
    output = transformer(x)
    print(f"  Output: {output.shape}")
    
    assert output.shape == (batch_size, d_model, seq_len + 1)  # +1 for CLS
    print("  ✓")
    
    # Test 2: Without CLS token
    print("\n[Test 2] Without CLS token")
    transformer = TransformerEncoder(
        d_model=d_model,
        nhead=8,
        num_layers=4,
        use_cls_token=False
    )
    
    output = transformer(x)
    print(f"  Input: {x.shape}")
    print(f"  Output: {output.shape}")
    
    assert output.shape == (batch_size, d_model, seq_len)
    print("  ✓")
    
    # Test 3: With attention mask
    print("\n[Test 3] With attention mask")
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    mask[:, -10:] = True  # Mask last 10 positions
    
    output = transformer(x, src_key_padding_mask=mask)
    print(f"  Input: {x.shape}, Mask: {mask.shape}")
    print(f"  Output: {output.shape}")
    print("  ✓")
    
    print("\n✓ All transformer tests passed!\n")


if __name__ == "__main__":
    test_transformer()