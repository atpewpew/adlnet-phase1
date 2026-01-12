"""
Main training script for EMG classification.
Uses Hydra for configuration management.

Usage:
    python scripts/train.py                          # Use default config
    python scripts/train.py +experiment=baseline     # Use specific experiment
    python scripts/train.py training.epochs=100      # Override parameters
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from datetime import datetime

from datasets import build_dataloaders
from models import build_model
from trainers import SupervisedTrainer
from utils.logging import setup_logger
from utils.seed import set_seed

logger = setup_logger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    """
    Main training function.
    
    Args:
        cfg: Hydra configuration
    """
    # Print configuration
    logger.info("=" * 80)
    logger.info("TRAINING CONFIGURATION")
    logger.info("=" * 80)
    logger.info(OmegaConf.to_yaml(cfg))
    logger.info("=" * 80)
    
    # Set random seed for reproducibility
    set_seed(cfg.seed)
    logger.info(f"Random seed set to: {cfg.seed}")
    
    # Setup device
    device = cfg.device
    if device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = 'cpu'
    
    logger.info(f"Using device: {device}")
    if device == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Build dataloaders
    logger.info("\n" + "=" * 80)
    logger.info("LOADING DATA")
    logger.info("=" * 80)
    
    train_loader, val_loader, dataset_info = build_dataloaders(
        cfg, 
        smoke_test=False
    )
    
    logger.info(f"Dataset: {dataset_info['name']}")
    logger.info(f"Training samples: {dataset_info['n_samples']}")
    logger.info(f"Classes: {dataset_info['n_classes']}")
    logger.info(f"Channels: {dataset_info['n_channels']}")
    logger.info(f"Sequence length: {dataset_info['sequence_length']}")
    logger.info(f"Training batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")
    
    # Build model
    logger.info("\n" + "=" * 80)
    logger.info("BUILDING MODEL")
    logger.info("=" * 80)
    
    model = build_model(
        config=cfg.model,
        n_channels=dataset_info['n_channels'],
        n_classes=dataset_info['n_classes'],
        input_length=dataset_info['sequence_length']
    )
    
    model_info = model.get_model_info()
    logger.info(f"Model: {model_info['model_name']}")
    logger.info(f"Total parameters: {model_info['total_parameters']:,}")
    logger.info(f"Trainable parameters: {model_info['trainable_parameters']:,}")
    
    if 'novel_techniques' in model_info:
        logger.info("Novel techniques enabled:")
        for technique, enabled in model_info['novel_techniques'].items():
            logger.info(f"  {technique}: {enabled}")
    
    # Create experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = cfg.experiment.name
    experiment_dir = Path(cfg.paths.experiments_root) / f"{experiment_name}_{timestamp}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"\nExperiment directory: {experiment_dir}")
    
    # Save configuration
    config_path = experiment_dir / "config.yaml"
    with open(config_path, 'w') as f:
        f.write(OmegaConf.to_yaml(cfg))
    logger.info(f"Configuration saved to: {config_path}")
    
    # Build trainer
    logger.info("\n" + "=" * 80)
    logger.info("INITIALIZING TRAINER")
    logger.info("=" * 80)
    
    trainer = SupervisedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        device=device,
        experiment_dir=experiment_dir,
        use_wandb=cfg.wandb.enabled
    )
    
    # Start training
    logger.info("\n" + "=" * 80)
    logger.info("STARTING TRAINING")
    logger.info("=" * 80)
    
    try:
        results = trainer.train(epochs=cfg.training.epochs)
        
        # Save final results
        import json
        results_path = experiment_dir / "results.json"
        
        # Convert to serializable format
        results_serializable = {
            'final_metrics': results['final_metrics'],
            'history': {
                k: [float(v) for v in vals] 
                for k, vals in results['history'].items()
            }
        }
        
        with open(results_path, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        
        logger.info(f"\nResults saved to: {results_path}")
        
        logger.info("\n" + "=" * 80)
        logger.info("TRAINING COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"\nBest checkpoint: {results['best_checkpoint']}")
        
    except KeyboardInterrupt:
        logger.warning("\n\nTraining interrupted by user!")
        logger.info("Saving current state...")
        trainer.save_checkpoint(experiment_dir / "interrupted_checkpoint.pth")
        logger.info("Checkpoint saved. You can resume training later.")
    
    except Exception as e:
        logger.error(f"\n\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()