"""
Training callbacks for early stopping, checkpointing, etc.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class EarlyStopping:
    """
    Early stopping to stop training when monitored metric stops improving.
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        monitor: str = 'val_loss',
        mode: str = 'min',
        verbose: bool = True
    ):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs with no improvement after which training stops
            min_delta: Minimum change to qualify as improvement
            monitor: Metric to monitor ('val_loss', 'val_acc', etc.)
            mode: 'min' for loss, 'max' for accuracy
            verbose: Whether to print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
        # Set comparison function
        # After negation for 'min' mode, we want higher (less negative) scores
        if mode == 'min':
            self.monitor_op = np.greater  # FIXED: use greater after negation
        elif mode == 'max':
            self.monitor_op = np.greater
        else:
            raise ValueError(f"Mode must be 'min' or 'max', got {mode}")
    
    def __call__(self, current_value: float, epoch: int) -> bool:
        """
        Check if training should stop.
        
        Args:
            current_value: Current value of monitored metric
            epoch: Current epoch number
            
        Returns:
            True if training should stop, False otherwise
        """
        # Convert to score (negate for 'min' mode so higher is better)
        if self.mode == 'min':
            score = -current_value
        else:
            score = current_value
        
        if self.best_score is None:
            # First epoch
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        # Check for improvement (score should be greater than best_score - min_delta)
        if self.monitor_op(score, self.best_score + self.min_delta):
            # Improvement
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            if self.verbose:
                logger.info(f"EarlyStopping: Metric improved to {current_value:.4f}")
        else:
            # No improvement
            self.counter += 1
            if self.verbose:
                # Convert best_score back to original metric
                best_value = -self.best_score if self.mode == 'min' else self.best_score
                logger.info(
                    f"EarlyStopping: No improvement for {self.counter}/{self.patience} epochs "
                    f"(best: {best_value:.4f} at epoch {self.best_epoch})"
                )
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    logger.info(f"EarlyStopping: Stopping training!")
                return True
        
        return False
    
    def state_dict(self) -> Dict:
        """Get state for checkpointing."""
        return {
            'counter': self.counter,
            'best_score': self.best_score,
            'best_epoch': self.best_epoch,
            'early_stop': self.early_stop
        }
    
    def load_state_dict(self, state: Dict):
        """Load state from checkpoint."""
        self.counter = state['counter']
        self.best_score = state['best_score']
        self.best_epoch = state['best_epoch']
        self.early_stop = state['early_stop']
class ModelCheckpoint:
    """
    Save model checkpoints based on monitored metric.
    """
    
    def __init__(
        self,
        dirpath: Path,
        filename: str = 'checkpoint_epoch_{epoch:03d}.pth',
        monitor: str = 'val_loss',
        mode: str = 'min',
        save_best_only: bool = True,
        save_last: bool = True,
        verbose: bool = True
    ):
        """
        Initialize model checkpoint callback.
        
        Args:
            dirpath: Directory to save checkpoints
            filename: Filename template (can use {epoch}, {monitor}, etc.)
            monitor: Metric to monitor
            mode: 'min' or 'max'
            save_best_only: Only save when metric improves
            save_last: Always save last checkpoint
            verbose: Whether to print messages
        """
        self.dirpath = Path(dirpath)
        self.dirpath.mkdir(parents=True, exist_ok=True)
        
        self.filename = filename
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_last = save_last
        self.verbose = verbose
        
        self.best_score = None
        self.best_epoch = 0
        
        # FIXED: Both modes use 'greater' after score transformation
        if mode == 'min':
            self.monitor_op = np.greater  # FIXED
        elif mode == 'max':
            self.monitor_op = np.greater
        else:
            raise ValueError(f"Mode must be 'min' or 'max', got {mode}")

    def __call__(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        metrics: Dict[str, float],
        **kwargs
    ) -> Optional[Path]:
        """
        Save checkpoint if conditions are met.
        
        Args:
            epoch: Current epoch
            model: Model to save
            optimizer: Optimizer to save
            metrics: Dictionary of metrics
            **kwargs: Additional items to save (scheduler, etc.)
            
        Returns:
            Path to saved checkpoint or None
        """
        current_value = metrics.get(self.monitor, None)
        
        if current_value is None:
            logger.warning(f"Metric '{self.monitor}' not found in metrics. Skipping checkpoint.")
            return None
        
        # Transform to score (negate for 'min' so higher is better)
        if self.mode == 'min':
            score = -current_value
        else:
            score = current_value
        
        # Check if we should save
        should_save = False
        is_best = False
        
        if not self.save_best_only:
            should_save = True
        else:
            if self.best_score is None:
                should_save = True
                is_best = True
                self.best_score = score
                self.best_epoch = epoch
            elif self.monitor_op(score, self.best_score):  # Now using 'greater' for both modes
                should_save = True
                is_best = True
                self.best_score = score
                self.best_epoch = epoch
        
        saved_path = None
        
        if should_save:
            # Create checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                **kwargs  # Additional items (scheduler, etc.)
            }
            
            # Generate filename
            filepath = self.dirpath / self.filename.format(
                epoch=epoch,
                monitor=self.monitor,
                **{k: v for k, v in metrics.items()}
            )
            
            # Save
            torch.save(checkpoint, filepath)
            saved_path = filepath
            
            if self.verbose:
                logger.info(f"Checkpoint saved: {filepath}")
            
            # Save best model separately
            if is_best:
                best_path = self.dirpath / 'best_model.pth'
                torch.save(checkpoint, best_path)
                if self.verbose:
                    logger.info(f"Best model saved: {best_path} (epoch {epoch}, {self.monitor}={current_value:.4f})")
        
        # Always save last checkpoint
        if self.save_last:
            last_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                **kwargs
            }
            last_path = self.dirpath / 'last_checkpoint.pth'
            torch.save(last_checkpoint, last_path)
        
        return saved_path

class LearningRateScheduler:
    """
    Wrapper for PyTorch learning rate schedulers with logging.
    """
    
    def __init__(
        self,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        verbose: bool = True
    ):
        """
        Initialize LR scheduler wrapper.
        
        Args:
            scheduler: PyTorch LR scheduler
            verbose: Whether to log LR changes
        """
        self.scheduler = scheduler
        self.verbose = verbose
        self.last_lr = None
    
    def step(self, metrics: Optional[Dict[str, float]] = None):
        """
        Step the scheduler.
        
        Args:
            metrics: Metrics dict (for ReduceLROnPlateau)
        """
        # Get LR before step
        current_lr = self.scheduler.get_last_lr()[0]
        
        # Step scheduler
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if metrics is not None:
                monitor_value = metrics.get('val_loss', None)
                if monitor_value is not None:
                    self.scheduler.step(monitor_value)
        else:
            self.scheduler.step()
        
        # Get LR after step
        new_lr = self.scheduler.get_last_lr()[0]
        
        # Log if changed
        if self.verbose and new_lr != current_lr:
            logger.info(f"Learning rate changed: {current_lr:.6f} -> {new_lr:.6f}")
        
        self.last_lr = new_lr
    
    def state_dict(self) -> Dict:
        """Get scheduler state."""
        return self.scheduler.state_dict()
    
    def load_state_dict(self, state: Dict):
        """Load scheduler state."""
        self.scheduler.load_state_dict(state)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Dict[str, Any],
    total_epochs: int
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """
    Build learning rate scheduler from config.
    
    Args:
        optimizer: Optimizer to schedule
        config: Scheduler configuration
        total_epochs: Total number of training epochs
        
    Returns:
        LR scheduler or None
    """
    scheduler_type = config.get('type', 'none')
    
    if scheduler_type == 'none':
        return None
    
    elif scheduler_type == 'step':
        # Step decay
        step_size = config.get('step_size', 30)
        gamma = config.get('gamma', 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )
    
    elif scheduler_type == 'cosine':
        # Cosine annealing (no warmup)
        T_max = config.get('T_max', total_epochs)
        eta_min = config.get('eta_min', 0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min
        )
    
    elif scheduler_type == 'cosine_warmup':
        # Cosine with warmup (custom implementation)
        warmup_epochs = config.get('warmup_epochs', 10)
        min_lr = config.get('min_lr', 1e-6)
        
        # IMPORTANT FIX: Ensure T_max is at least 1
        # If warmup >= total epochs, reduce warmup appropriately
        if warmup_epochs >= total_epochs:
            # Use half of total epochs for warmup, minimum 1
            warmup_epochs = max(1, total_epochs // 2)
            logger.warning(
                f"Warmup epochs ({config.get('warmup_epochs')}) >= total epochs ({total_epochs}). "
                f"Reducing warmup to {warmup_epochs} epochs for this run."
            )
        
        # Calculate T_max (guaranteed to be at least 1)
        T_max = max(1, total_epochs - warmup_epochs)
        
        logger.info(f"CosineAnnealingLR: T_max={T_max}, warmup_epochs={warmup_epochs}, total_epochs={total_epochs}")
        
        # Use CosineAnnealingLR after warmup
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=min_lr
        )
    
    elif scheduler_type == 'plateau':
        # Reduce on plateau
        mode = config.get('mode', 'min')
        factor = config.get('factor', 0.5)
        patience = config.get('patience', 10)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience, verbose=True
        )
    
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    return LearningRateScheduler(scheduler, verbose=True)

def test_callbacks():
    """Test callback functions."""
    print("Testing Callbacks...")
    
    # Test 1: Early Stopping
    print("\n[Test 1] EarlyStopping")
    early_stop = EarlyStopping(patience=3, monitor='val_loss', mode='min', verbose=False)
    
    losses = [1.0, 0.9, 0.85, 0.86, 0.87, 0.88]
    for epoch, loss in enumerate(losses):
        should_stop = early_stop(loss, epoch)
        print(f"  Epoch {epoch}, Loss: {loss:.2f}, Stop: {should_stop}, Counter: {early_stop.counter}")
    
    assert early_stop.early_stop == True
    print("  ✓")
    
    # Test 2: Model Checkpoint
    print("\n[Test 2] ModelCheckpoint")
    import tempfile
    import shutil
    
    temp_dir = Path(tempfile.mkdtemp())
    
    try:
        checkpoint_callback = ModelCheckpoint(
            dirpath=temp_dir,
            monitor='val_loss',
            mode='min',
            save_best_only=True,
            verbose=False
        )
        
        # Dummy model and optimizer
        model = torch.nn.Linear(10, 5)
        optimizer = torch.optim.Adam(model.parameters())
        
        # Save checkpoints with decreasing loss
        for epoch in range(5):
            metrics = {'val_loss': 1.0 - epoch * 0.1}
            path = checkpoint_callback(epoch, model, optimizer, metrics)
            if path:
                print(f"  Epoch {epoch}, Saved: {path.name}")
        
        # Check best model exists
        assert (temp_dir / 'best_model.pth').exists()
        print("  ✓")
    
    finally:
        shutil.rmtree(temp_dir)
    
    print("\n✓ All callback tests passed!\n")


if __name__ == "__main__":
    test_callbacks()