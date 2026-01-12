"""
Classification heads for EMG models.
Convert feature representations to class predictions.
"""

import torch
import torch.nn as nn
from typing import List, Optional


class MLPHead(nn.Module):
    """
    Multi-layer perceptron classification head.
    """
    
    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.3,
        use_batch_norm: bool = False
    ):
        """
        Initialize MLP head.
        
        Args:
            input_dim: Input feature dimension
            n_classes: Number of output classes
            hidden_dims: List of hidden layer dimensions (empty for linear head)
            dropout: Dropout probability
            use_batch_norm: Whether to use batch normalization
        """
        super().__init__()
        
        if hidden_dims is None or len(hidden_dims) == 0:
            # Simple linear classifier
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(input_dim, n_classes)
            )
        else:
            # Multi-layer MLP
            layers = []
            current_dim = input_dim
            
            for hidden_dim in hidden_dims:
                layers.append(nn.Dropout(dropout))
                layers.append(nn.Linear(current_dim, hidden_dim))
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU(inplace=True))
                current_dim = hidden_dim
            
            # Final layer
            layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(current_dim, n_classes))
            
            self.head = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input features of shape (batch, input_dim)
            
        Returns:
            Class logits of shape (batch, n_classes)
        """
        return self.head(x)


class TransformerClassificationHead(nn.Module):
    """
    Classification head for transformer outputs.
    Extracts features and applies MLP.
    """
    
    def __init__(
        self,
        d_model: int,
        n_classes: int,
        pooling: str = 'cls',  # 'cls', 'mean', 'max', or 'attention'
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.3,
        use_cls_token: bool = True
    ):
        """
        Initialize transformer classification head.
        
        Args:
            d_model: Transformer model dimension
            n_classes: Number of classes
            pooling: How to pool sequence features
                - 'cls': Use CLS token representation
                - 'mean': Global average pooling
                - 'max': Global max pooling
                - 'attention': Learned attention pooling
            hidden_dims: Hidden dimensions for MLP
            dropout: Dropout probability
            use_cls_token: Whether the input has a CLS token
        """
        super().__init__()
        
        self.pooling = pooling
        self.use_cls_token = use_cls_token
        
        if pooling == 'attention':
            # Learnable attention weights over sequence
            self.attention_weights = nn.Linear(d_model, 1)
        
        # MLP head
        self.mlp = MLPHead(
            input_dim=d_model,
            n_classes=n_classes,
            hidden_dims=hidden_dims,
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Transformer output of shape (batch, d_model, seq_len)
               If use_cls_token=True, assumes first position is CLS
            
        Returns:
            Class logits of shape (batch, n_classes)
        """
        # Transpose to (batch, seq_len, d_model)
        x = x.transpose(1, 2)
        
        if self.pooling == 'cls':
            if self.use_cls_token:
                # Extract CLS token (first position)
                pooled = x[:, 0, :]  # (batch, d_model)
            else:
                # Fallback to mean pooling if no CLS token
                pooled = x.mean(dim=1)
        elif self.pooling == 'mean':
            if self.use_cls_token:
                # Exclude CLS token
                pooled = x[:, 1:, :].mean(dim=1)
            else:
                pooled = x.mean(dim=1)
        elif self.pooling == 'max':
            if self.use_cls_token:
                pooled = x[:, 1:, :].max(dim=1)[0]
            else:
                pooled = x.max(dim=1)[0]
        elif self.pooling == 'attention':
            # Compute attention weights
            attn_scores = self.attention_weights(x)  # (batch, seq_len, 1)
            attn_weights = torch.softmax(attn_scores, dim=1)  # (batch, seq_len, 1)
            
            # Weighted sum
            pooled = (x * attn_weights).sum(dim=1)  # (batch, d_model)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")
        
        # Apply MLP
        logits = self.mlp(pooled)
        
        return logits


def test_heads():
    """Test classification heads."""
    print("Testing Classification Heads...")
    
    batch_size = 8
    n_classes = 21
    
    # Test 1: MLPHead (simple)
    print("\n[Test 1] MLPHead (simple linear)")
    head = MLPHead(input_dim=256, n_classes=n_classes, hidden_dims=[])
    x = torch.randn(batch_size, 256)
    logits = head(x)
    print(f"  Input: {x.shape}, Output: {logits.shape}")
    assert logits.shape == (batch_size, n_classes)
    print("  ✓")
    
    # Test 2: MLPHead (with hidden layers)
    print("\n[Test 2] MLPHead (with hidden layers)")
    head = MLPHead(input_dim=256, n_classes=n_classes, hidden_dims=[128, 64])
    logits = head(x)
    print(f"  Input: {x.shape}, Output: {logits.shape}")
    assert logits.shape == (batch_size, n_classes)
    print("  ✓")
    
    # Test 3: TransformerClassificationHead (CLS pooling)
    print("\n[Test 3] TransformerClassificationHead (CLS)")
    head = TransformerClassificationHead(
        d_model=256,
        n_classes=n_classes,
        pooling='cls',
        use_cls_token=True
    )
    x = torch.randn(batch_size, 256, 126)  # 125 + 1 CLS token
    logits = head(x)
    print(f"  Input: {x.shape}, Output: {logits.shape}")
    assert logits.shape == (batch_size, n_classes)
    print("  ✓")
    
    # Test 4: TransformerClassificationHead (attention pooling)
    print("\n[Test 4] TransformerClassificationHead (attention)")
    head = TransformerClassificationHead(
        d_model=256,
        n_classes=n_classes,
        pooling='attention',
        use_cls_token=False
    )
    x = torch.randn(batch_size, 256, 125)
    logits = head(x)
    print(f"  Input: {x.shape}, Output: {logits.shape}")
    assert logits.shape == (batch_size, n_classes)
    print("  ✓")
    
    print("\n✓ All head tests passed!\n")


if __name__ == "__main__":
    test_heads()