"""
Supervised trainer for EMG classification.
Implements the complete training loop with all callbacks and logging.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Optional, Any, List
from omegaconf import DictConfig
import logging

from .base_trainer import BaseTrainer
from .metrics import MetricsCalculator, AverageMeter
from .losses import build_loss_function
from .callbacks import EarlyStopping, ModelCheckpoint, build_scheduler
from .progress import ProgressTracker, TrainingLogger

logger = logging.getLogger(__name__)

# Weights & Biases (optional)
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logger.warning("Weights & Biases not available. Install with: pip install wandb")


class SupervisedTrainer(BaseTrainer):
    """
    Supervised trainer for classification tasks.
    
    Includes:
    - Training and validation loops
    - Metrics tracking
    - Early stopping
    - Model checkpointing
    - Learning rate scheduling
    - W&B logging (optional)
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: DictConfig,
        device: str = 'cuda',
        experiment_dir: Optional[Path] = None,
        use_wandb: bool = False
    ):
        """
        Initialize supervised trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration
            device: Device to train on
            experiment_dir: Directory to save outputs
            use_wandb: Whether to use Weights & Biases logging
        """
        # Build optimizer
        optimizer = self._build_optimizer(model, config.training.optimizer)
        
        super().__init__(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            config=config
        )
        
        # Experiment directory
        self.experiment_dir = experiment_dir or Path('experiments/default')
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Build loss function
        self.criterion = build_loss_function(
            config.training.loss,
            device=device
        )
        
        # Build learning rate scheduler
        self.scheduler = build_scheduler(
            optimizer=self.optimizer,
            config=config.training.scheduler,
            total_epochs=config.training.epochs
        )
        
        # Metrics calculators
        n_classes = config.dataset.n_classes
        class_names = config.dataset.get('class_names', None)
        self.train_metrics = MetricsCalculator(n_classes, class_names)
        self.val_metrics = MetricsCalculator(n_classes, class_names)
        
        # Callbacks
        self._setup_callbacks(config.training)
        
        # Progress tracking
        self.progress_tracker = ProgressTracker(
            total_epochs=config.training.epochs,
            steps_per_epoch=len(train_loader)
        )
        self.train_logger = TrainingLogger(
            log_interval=config.training.get('log_interval', 10)
        )
        
        # Weights & Biases
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            self._init_wandb(config)
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        logger.info("SupervisedTrainer initialized")
        logger.info(f"  Loss: {config.training.loss.type}")
        logger.info(f"  Optimizer: {config.training.optimizer.type}")
        logger.info(f"  Scheduler: {config.training.scheduler.type}")
        logger.info(f"  Early stopping: {config.training.early_stopping.enabled}")
        logger.info(f"  W&B logging: {self.use_wandb}")
    
    def _build_optimizer(self, model: nn.Module, config: Dict) -> torch.optim.Optimizer:
        """Build optimizer from config."""
        optimizer_type = config.type.lower()
        lr = config.lr
        weight_decay = config.get('weight_decay', 0.0)
        
        if optimizer_type == 'adam':
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_type == 'adamw':
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=config.get('betas', (0.9, 0.999))
            )
        elif optimizer_type == 'sgd':
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=lr,
                momentum=config.get('momentum', 0.9),
                weight_decay=weight_decay,
                nesterov=config.get('nesterov', False)
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
        
        return optimizer
    
    def _setup_callbacks(self, config: Dict):
        """Setup training callbacks."""
        # Early stopping
        if config.early_stopping.enabled:
            self.early_stopping = EarlyStopping(
                patience=config.early_stopping.patience,
                min_delta=config.early_stopping.get('min_delta', 0.0),
                monitor=config.early_stopping.monitor,
                mode=config.checkpoint.mode,
                verbose=True
            )
        else:
            self.early_stopping = None
        
        # Model checkpointing
        self.checkpoint_callback = ModelCheckpoint(
            dirpath=self.experiment_dir / 'checkpoints',
            monitor=config.checkpoint.monitor,
            mode=config.checkpoint.mode,
            save_best_only=config.checkpoint.save_best,
            save_last=config.checkpoint.save_last,
            verbose=True
        )
    
    def _init_wandb(self, config: DictConfig):
        """Initialize Weights & Biases."""
        if not config.wandb.enabled:
            self.use_wandb = False
            return
        
        wandb.init(
            project=config.wandb.project,
            entity=config.wandb.get('entity'),
            config=dict(config),
            name=config.experiment.name,
            tags=config.experiment.get('tags', []),
            notes=config.experiment.get('notes', ''),
            mode=config.wandb.get('mode', 'online')
        )
        
        # Watch model
        wandb.watch(self.model, log='all', log_freq=100)
        
        logger.info(f"W&B initialized: {wandb.run.name}")
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.train_metrics.reset()
        
        loss_meter = AverageMeter('loss')
        
        self.progress_tracker.start_epoch()
        
        for batch_idx, (data, labels, metadata) in enumerate(self.train_loader):
            # Move to device
            data = data.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(data)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.training.get('gradient_clip_norm'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip_norm
                )
            
            self.optimizer.step()
            
            # Update metrics
            loss_meter.update(loss.item(), data.size(0))
            self.train_metrics.update(outputs, labels, loss.item())
            
            # Log batch
            if (batch_idx + 1) % self.config.training.log_interval == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                self.train_logger.log_batch(
                    epoch=self.current_epoch,
                    batch_idx=batch_idx,
                    total_batches=len(self.train_loader),
                    loss=loss_meter.avg,
                    lr=current_lr
                )
            
            # Update progress
            self.progress_tracker.update_step()
            self.global_step += 1
        
        # Compute epoch metrics
        metrics = self.train_metrics.compute()
        
        return metrics
    
    def validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        self.val_metrics.reset()
        
        loss_meter = AverageMeter('val_loss')
        
        with torch.no_grad():
            for data, labels, metadata in self.val_loader:
                # Move to device
                data = data.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                loss = self.criterion(outputs, labels)
                
                # Update metrics
                loss_meter.update(loss.item(), data.size(0))
                self.val_metrics.update(outputs, labels, loss.item())
        
        # Compute metrics
        metrics = self.val_metrics.compute()
        
        return metrics
    
    def train(self, epochs: int) -> Dict[str, Any]:
        """
        Main training loop.
        
        Args:
            epochs: Number of epochs to train
            
        Returns:
            Training history
        """
        logger.info("=" * 60)
        logger.info("STARTING TRAINING")
        logger.info("=" * 60)
        logger.info(f"Total epochs: {epochs}")
        logger.info(f"Training batches: {len(self.train_loader)}")
        logger.info(f"Validation batches: {len(self.val_loader)}")
        logger.info("=" * 60)
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Log epoch start
            self.train_logger.log_epoch_start(epoch, epochs)
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['learning_rate'].append(current_lr)
            
            # Log epoch end
            epoch_time = self.progress_tracker.get_epoch_time()
            remaining_time = self.progress_tracker.estimate_remaining_time(epoch, 0)
            
            self.train_logger.log_epoch_end(
                epoch=epoch,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                epoch_time=epoch_time,
                remaining_time=remaining_time
            )
            
            # W&B logging
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train/loss': train_metrics['loss'],
                    'train/accuracy': train_metrics['accuracy'],
                    'train/f1_macro': train_metrics['f1_macro'],
                    'val/loss': val_metrics['loss'],
                    'val/accuracy': val_metrics['accuracy'],
                    'val/f1_macro': val_metrics['f1_macro'],
                    'learning_rate': current_lr
                }, step=epoch)
            
            # Save checkpoint
            checkpoint_metrics = {
                'val_loss': val_metrics['loss'],
                'val_acc': val_metrics['accuracy']
            }
            scheduler_state = self.scheduler.state_dict() if self.scheduler else None
            
            self.checkpoint_callback(
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                metrics=checkpoint_metrics,
                scheduler_state_dict=scheduler_state
            )
            
            # Learning rate scheduling
            if self.scheduler:
                self.scheduler.step(checkpoint_metrics)
            
            # Early stopping
            if self.early_stopping:
                monitor_value = val_metrics[self.early_stopping.monitor.replace('val_', '')]
                should_stop = self.early_stopping(monitor_value, epoch)
                
                if should_stop:
                    logger.info(f"Early stopping triggered at epoch {epoch}")
                    break
        
        # Training complete
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 60)
        
        # Final metrics
        final_metrics = {
            'final_train_loss': self.history['train_loss'][-1],
            'final_train_acc': self.history['train_acc'][-1],
            'final_val_loss': self.history['val_loss'][-1],
            'final_val_acc': self.history['val_acc'][-1],
            'best_epoch': self.checkpoint_callback.best_epoch,
            'total_epochs': self.current_epoch + 1
        }
        
        logger.info("Final Metrics:")
        for key, value in final_metrics.items():
            logger.info(f"  {key}: {value}")
        
        if self.use_wandb:
            wandb.log(final_metrics)
            wandb.finish()
        
        return {
            'history': self.history,
            'final_metrics': final_metrics,
            'best_checkpoint': self.experiment_dir / 'checkpoints' / 'best_model.pth'
        }