"""
Training infrastructure package.
"""

from .metrics import MetricsCalculator, AverageMeter
from .losses import LabelSmoothingCrossEntropy, FocalLoss, build_loss_function
from .callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler, build_scheduler
from .progress import ProgressTracker, TrainingLogger
from .base_trainer import BaseTrainer
from .supervised_trainer import SupervisedTrainer

__all__ = [
    # Metrics
    'MetricsCalculator',
    'AverageMeter',
    # Losses
    'LabelSmoothingCrossEntropy',
    'FocalLoss',
    'build_loss_function',
    # Callbacks
    'EarlyStopping',
    'ModelCheckpoint',
    'LearningRateScheduler',
    'build_scheduler',
    # Progress
    'ProgressTracker',
    'TrainingLogger',
    # Trainers
    'BaseTrainer',
    'SupervisedTrainer',
]