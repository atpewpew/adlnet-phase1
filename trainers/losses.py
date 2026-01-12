"""
Loss functions for EMG classification.
Includes standard cross-entropy, label smoothing, and focal loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy loss with label smoothing.
    Prevents overconfidence and improves generalization.
    """
    
    def __init__(self, smoothing: float = 0.1):
        """
        Initialize label smoothing loss.
        
        Args:
            smoothing: Smoothing factor (0.0 = no smoothing, 0.1 typical)
        """
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute loss.
        
        Args:
            pred: Predictions (logits), shape (batch_size, n_classes)
            target: Target labels, shape (batch_size,)
            
        Returns:
            Loss value
        """
        n_classes = pred.size(-1)
        
        # Log softmax
        log_probs = F.log_softmax(pred, dim=-1)
        
        # Create smoothed labels
        with torch.no_grad():
            # True label gets confidence, others get smoothing / (n_classes - 1)
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        
        # Compute loss
        loss = (-true_dist * log_probs).sum(dim=-1).mean()
        
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Focuses training on hard examples.
    
    Reference: Lin et al. "Focal Loss for Dense Object Detection"
    """
    
    def __init__(
        self, 
        alpha: Optional[torch.Tensor] = None, 
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        """
        Initialize focal loss.
        
        Args:
            alpha: Class weights, shape (n_classes,)
            gamma: Focusing parameter (0 = cross-entropy, 2 typical)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            pred: Predictions (logits), shape (batch_size, n_classes)
            target: Target labels, shape (batch_size,)
            
        Returns:
            Loss value
        """
        # Softmax probabilities
        probs = F.softmax(pred, dim=-1)
        
        # Get probability of true class
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        p_t = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        
        # Focal term: (1 - p_t)^gamma
        focal_term = (1 - p_t) ** self.gamma
        
        # Focal loss
        loss = focal_term * ce_loss
        
        # Apply class weights if provided
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, target)
            loss = alpha_t * loss
        
        # Reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


def build_loss_function(config: dict, device: str = 'cuda') -> nn.Module:
    """
    Build loss function from configuration.
    
    Args:
        config: Loss configuration dictionary
        device: Device to put loss on
        
    Returns:
        Loss function module
    """
    loss_type = config.get('type', 'cross_entropy')
    
    if loss_type == 'cross_entropy':
        # Standard cross-entropy
        loss_fn = nn.CrossEntropyLoss()
        
    elif loss_type == 'label_smoothing':
        # Cross-entropy with label smoothing
        smoothing = config.get('label_smoothing', 0.1)
        loss_fn = LabelSmoothingCrossEntropy(smoothing=smoothing)
        
    elif loss_type == 'focal':
        # Focal loss
        gamma = config.get('gamma', 2.0)
        alpha = config.get('alpha', None)
        
        if alpha is not None:
            alpha = torch.tensor(alpha, dtype=torch.float32, device=device)
        
        loss_fn = FocalLoss(alpha=alpha, gamma=gamma)
        
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    return loss_fn


def test_losses():
    """Test loss functions."""
    print("Testing Loss Functions...")
    
    batch_size = 16
    n_classes = 21
    
    # Create dummy data
    logits = torch.randn(batch_size, n_classes)
    targets = torch.randint(0, n_classes, (batch_size,))
    
    # Test 1: Standard Cross-Entropy
    print("\n[Test 1] CrossEntropyLoss")
    ce_loss = nn.CrossEntropyLoss()
    loss = ce_loss(logits, targets)
    print(f"  Loss: {loss.item():.4f}")
    assert loss.item() > 0
    print("  ✓")
    
    # Test 2: Label Smoothing
    print("\n[Test 2] LabelSmoothingCrossEntropy")
    ls_loss = LabelSmoothingCrossEntropy(smoothing=0.1)
    loss = ls_loss(logits, targets)
    print(f"  Loss: {loss.item():.4f}")
    assert loss.item() > 0
    print("  ✓")
    
    # Test 3: Focal Loss
    print("\n[Test 3] FocalLoss")
    focal_loss = FocalLoss(gamma=2.0)
    loss = focal_loss(logits, targets)
    print(f"  Loss: {loss.item():.4f}")
    assert loss.item() > 0
    print("  ✓")
    
    # Test 4: Focal Loss with class weights
    print("\n[Test 4] FocalLoss with alpha")
    alpha = torch.ones(n_classes) * 0.5
    focal_loss = FocalLoss(alpha=alpha, gamma=2.0)
    loss = focal_loss(logits, targets)
    print(f"  Loss: {loss.item():.4f}")
    assert loss.item() > 0
    print("  ✓")
    
    # Test 5: Build from config
    print("\n[Test 5] Build from config")
    configs = [
        {'type': 'cross_entropy'},
        {'type': 'label_smoothing', 'label_smoothing': 0.1},
        {'type': 'focal', 'gamma': 2.0}
    ]
    
    for cfg in configs:
        loss_fn = build_loss_function(cfg, device='cpu')
        loss = loss_fn(logits, targets)
        print(f"  {cfg['type']}: {loss.item():.4f}")
        assert loss.item() > 0
    print("  ✓")
    
    print("\n✓ All loss function tests passed!\n")


if __name__ == "__main__":
    test_losses()