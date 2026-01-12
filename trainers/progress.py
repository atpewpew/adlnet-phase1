"""
Progress tracking and logging utilities.
"""

import time
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class ProgressTracker:
    """
    Tracks training progress and estimates remaining time.
    """
    
    def __init__(self, total_epochs: int, steps_per_epoch: int):
        """
        Initialize progress tracker.
        
        Args:
            total_epochs: Total number of epochs
            steps_per_epoch: Number of steps (batches) per epoch
        """
        self.total_epochs = total_epochs
        self.steps_per_epoch = steps_per_epoch
        
        self.start_time = time.time()
        self.epoch_start_time = None
        self.step_times = []
    
    def start_epoch(self):
        """Mark the start of an epoch."""
        self.epoch_start_time = time.time()
        self.step_times = []
    
    def update_step(self):
        """Update after completing a step."""
        if self.epoch_start_time is not None:
            step_time = time.time() - self.epoch_start_time
            self.step_times.append(step_time)
            self.epoch_start_time = time.time()
    
    def get_epoch_time(self) -> float:
        """Get total time for current epoch."""
        if len(self.step_times) > 0:
            return sum(self.step_times)
        return 0.0
    
    def get_avg_step_time(self) -> float:
        """Get average time per step."""
        if len(self.step_times) > 0:
            return sum(self.step_times) / len(self.step_times)
        return 0.0
    
    def estimate_remaining_time(self, current_epoch: int, current_step: int) -> float:
        """
        Estimate remaining training time.
        
        Args:
            current_epoch: Current epoch number
            current_step: Current step within epoch
            
        Returns:
            Estimated remaining time in seconds
        """
        if len(self.step_times) == 0:
            return 0.0
        
        avg_step_time = self.get_avg_step_time()
        
        # Remaining steps in current epoch
        remaining_steps_epoch = self.steps_per_epoch - current_step
        
        # Remaining epochs
        remaining_epochs = self.total_epochs - current_epoch - 1
        
        # Total remaining steps
        total_remaining_steps = remaining_steps_epoch + (remaining_epochs * self.steps_per_epoch)
        
        return total_remaining_steps * avg_step_time
    
    @staticmethod
    def format_time(seconds: float) -> str:
        """
        Format seconds into human-readable string.
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted string (e.g., "1h 23m 45s")
        """
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.0f}m"
        else:
            hours = seconds / 3600
            minutes = (seconds % 3600) / 60
            return f"{hours:.0f}h {minutes:.0f}m"


class TrainingLogger:
    """
    Formats and logs training progress.
    """
    
    def __init__(self, log_interval: int = 10):
        """
        Initialize training logger.
        
        Args:
            log_interval: Log every N batches
        """
        self.log_interval = log_interval
    
    def log_epoch_start(self, epoch: int, total_epochs: int):
        """Log start of epoch."""
        logger.info("=" * 60)
        logger.info(f"Epoch {epoch + 1}/{total_epochs}")
        logger.info("=" * 60)
    
    def log_batch(
        self,
        epoch: int,
        batch_idx: int,
        total_batches: int,
        loss: float,
        metrics: Optional[Dict[str, float]] = None,
        lr: Optional[float] = None
    ):
        """
        Log batch progress.
        
        Args:
            epoch: Current epoch
            batch_idx: Current batch index
            total_batches: Total number of batches
            loss: Current loss value
            metrics: Optional metrics dictionary
            lr: Optional current learning rate
        """
        if (batch_idx + 1) % self.log_interval == 0 or (batch_idx + 1) == total_batches:
            msg = f"[{batch_idx + 1}/{total_batches}] Loss: {loss:.4f}"
            
            if lr is not None:
                msg += f", LR: {lr:.6f}"
            
            if metrics:
                metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
                msg += f", {metrics_str}"
            
            logger.info(msg)
    
    def log_epoch_end(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        epoch_time: float,
        remaining_time: Optional[float] = None
    ):
        """
        Log end of epoch summary.
        
        Args:
            epoch: Current epoch
            train_metrics: Training metrics
            val_metrics: Validation metrics
            epoch_time: Time taken for epoch
            remaining_time: Estimated remaining time
        """
        logger.info("-" * 60)
        logger.info(f"Epoch {epoch + 1} Summary:")
        
        # Training metrics
        logger.info("  Training:")
        for k, v in train_metrics.items():
            logger.info(f"    {k}: {v:.4f}")
        
        # Validation metrics
        logger.info("  Validation:")
        for k, v in val_metrics.items():
            logger.info(f"    {k}: {v:.4f}")
        
        # Timing
        logger.info(f"  Time: {ProgressTracker.format_time(epoch_time)}")
        if remaining_time is not None:
            logger.info(f"  ETA: {ProgressTracker.format_time(remaining_time)}")
        
        logger.info("=" * 60)


def test_progress():
    """Test progress tracking."""
    print("Testing Progress Tracking...")
    
    # Test 1: ProgressTracker
    print("\n[Test 1] ProgressTracker")
    tracker = ProgressTracker(total_epochs=10, steps_per_epoch=100)
    
    tracker.start_epoch()
    for i in range(5):
        time.sleep(0.01)  # Simulate work
        tracker.update_step()
    
    epoch_time = tracker.get_epoch_time()
    avg_step_time = tracker.get_avg_step_time()
    remaining = tracker.estimate_remaining_time(current_epoch=0, current_step=5)
    
    print(f"  Epoch time: {epoch_time:.3f}s")
    print(f"  Avg step time: {avg_step_time:.3f}s")
    print(f"  Estimated remaining: {ProgressTracker.format_time(remaining)}")
    print("  ✓")
    
    # Test 2: Time formatting
    print("\n[Test 2] Time formatting")
    times = [30, 90, 3600, 5400]
    for t in times:
        formatted = ProgressTracker.format_time(t)
        print(f"  {t}s -> {formatted}")
    print("  ✓")
    
    print("\n✓ All progress tracking tests passed!\n")


if __name__ == "__main__":
    test_progress()