"""
Fusion modules for combining multi-modal features.
Combines time-domain and frequency-domain representations.
"""

import torch
import torch.nn as nn
from typing import Optional, Literal


class ConcatenateFusion(nn.Module):
    """
    Simple concatenation fusion.
    Concatenates features along channel dimension and optionally reduces.
    """
    
    def __init__(
        self,
        dim1: int,
        dim2: int,
        output_dim: Optional[int] = None
    ):
        """
        Initialize concatenate fusion.
        
        Args:
            dim1: Feature dimension of first modality
            dim2: Feature dimension of second modality
            output_dim: Output dimension (if None, keeps concatenated dimension)
        """
        super().__init__()
        
        self.output_dim = output_dim or (dim1 + dim2)
        
        if output_dim is not None and output_dim != (dim1 + dim2):
            # Need to reduce dimension
            self.reduction = nn.Conv1d(dim1 + dim2, output_dim, kernel_size=1)
        else:
            self.reduction = nn.Identity()
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Fuse two feature tensors.
        
        Args:
            x1: First features (batch, dim1, seq_len)
            x2: Second features (batch, dim2, seq_len)
            
        Returns:
            Fused features (batch, output_dim, seq_len)
        """
        # Concatenate along channel dimension
        fused = torch.cat([x1, x2], dim=1)  # (batch, dim1+dim2, seq_len)
        
        # Reduce if needed
        fused = self.reduction(fused)
        
        return fused


class AttentionFusion(nn.Module):
    """
    Attention-based fusion.
    Learns to weight the importance of each modality dynamically.
    """
    
    def __init__(
        self,
        dim1: int,
        dim2: int,
        hidden_dim: int = 128
    ):
        """
        Initialize attention fusion.
        
        Args:
            dim1: Feature dimension of first modality
            dim2: Feature dimension of second modality
            hidden_dim: Hidden dimension for attention network
        """
        super().__init__()
        
        # Ensure both modalities have same dimension
        if dim1 != dim2:
            self.proj1 = nn.Conv1d(dim1, dim2, kernel_size=1)
            self.feature_dim = dim2
        else:
            self.proj1 = nn.Identity()
            self.feature_dim = dim1
        
        # Attention network
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(1),
            nn.Linear(self.feature_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Fuse with learned attention weights.
        
        Args:
            x1: First features (batch, dim1, seq_len)
            x2: Second features (batch, dim2, seq_len)
            
        Returns:
            Fused features (batch, feature_dim, seq_len)
        """
        # Project to same dimension if needed
        x1_proj = self.proj1(x1)
        
        # Concatenate for attention computation
        concat = torch.cat([x1_proj, x2], dim=1)  # (batch, 2*feature_dim, seq_len)
        
        # Compute attention weights
        weights = self.attention(concat)  # (batch, 2)
        
        # Apply weights
        w1 = weights[:, 0].view(-1, 1, 1)  # (batch, 1, 1)
        w2 = weights[:, 1].view(-1, 1, 1)
        
        fused = w1 * x1_proj + w2 * x2
        
        return fused


class AdaptiveFusion(nn.Module):
    """
    Adaptive fusion that can switch between different fusion strategies.
    """
    
    def __init__(
        self,
        dim1: int,
        dim2: int,
        output_dim: int,
        fusion_type: str = 'concat'
    ):
        """
        Initialize adaptive fusion.
        
        Args:
            dim1: Feature dimension of first modality
            dim2: Feature dimension of second modality
            output_dim: Desired output dimension
            fusion_type: Type of fusion ('concat'/'concatenate', 'attention', or 'add')
        """
        super().__init__()
        
        # Normalize fusion type (accept both 'concat' and 'concatenate')
        if fusion_type == 'concatenate':
            fusion_type = 'concat'
        
        self.fusion_type = fusion_type
        
        if fusion_type == 'concat':
            self.fusion = ConcatenateFusion(dim1, dim2, output_dim)
        elif fusion_type == 'attention':
            self.fusion = AttentionFusion(dim1, dim2)
            # May need projection to output_dim
            if dim1 != output_dim and dim2 != output_dim:
                self.output_proj = nn.Conv1d(max(dim1, dim2), output_dim, kernel_size=1)
            else:
                self.output_proj = nn.Identity()
        elif fusion_type == 'add':
            # Projection to same dimension, then add
            self.proj1 = nn.Conv1d(dim1, output_dim, kernel_size=1) if dim1 != output_dim else nn.Identity()
            self.proj2 = nn.Conv1d(dim2, output_dim, kernel_size=1) if dim2 != output_dim else nn.Identity()
        else:
            raise ValueError(
                f"Unknown fusion type: {fusion_type}. "
                f"Must be 'concat', 'concatenate', 'attention', or 'add'"
            )
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Fuse features.
        
        Args:
            x1: First features
            x2: Second features
            
        Returns:
            Fused features
        """
        if self.fusion_type == 'concat':
            return self.fusion(x1, x2)
        elif self.fusion_type == 'attention':
            fused = self.fusion(x1, x2)
            return self.output_proj(fused)
        else:  # add
            return self.proj1(x1) + self.proj2(x2)


def test_fusion():
    """Test fusion modules."""
    print("Testing Fusion Modules...")
    
    batch_size = 4
    seq_len = 125
    dim1, dim2 = 256, 256
    
    x1 = torch.randn(batch_size, dim1, seq_len)
    x2 = torch.randn(batch_size, dim2, seq_len)
    
    # Test 1: ConcatenateFusion
    print("\n[Test 1] ConcatenateFusion")
    fusion = ConcatenateFusion(dim1, dim2, output_dim=256)
    out = fusion(x1, x2)
    print(f"  Input1: {x1.shape}, Input2: {x2.shape}")
    print(f"  Output: {out.shape}")
    assert out.shape == (batch_size, 256, seq_len)
    print("  ✓")
    
    # Test 2: AttentionFusion
    print("\n[Test 2] AttentionFusion")
    fusion = AttentionFusion(dim1, dim2)
    out = fusion(x1, x2)
    print(f"  Input1: {x1.shape}, Input2: {x2.shape}")
    print(f"  Output: {out.shape}")
    assert out.shape == (batch_size, 256, seq_len)
    print("  ✓")
    
    # Test 3: AdaptiveFusion (all types)
    print("\n[Test 3] AdaptiveFusion")
    for fusion_type in ['concat', 'concatenate', 'attention', 'add']:
        print(f"  Testing {fusion_type} fusion:")
        fusion = AdaptiveFusion(dim1, dim2, output_dim=256, fusion_type=fusion_type)
        out = fusion(x1, x2)
        print(f"    Output: {out.shape}")
        assert out.shape == (batch_size, 256, seq_len)
        print(f"    ✓")
    
    print("\n✓ All fusion tests passed!\n")


if __name__ == "__main__":
    test_fusion()