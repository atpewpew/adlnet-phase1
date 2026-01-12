"""
Smoke test script for quick validation.
Trains on a small subset of data for a few epochs.

Usage:
    python scripts/smoke_test.py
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
def smoke_test(cfg: DictConfig):
    """
    Run smoke test.
    
    Args:
        cfg: Hydra configuration
    """
    logger.info("=" * 80)
    logger.info("🔥 SMOKE TEST - Quick Pipeline Validation")
    logger.info("=" * 80)
    logger.info("\nThis will:")
    logger.info("  - Use only 2-3 subjects")
    logger.info("  - Use only 5 classes")
    logger.info("  - Train for 10 epochs")
    logger.info("  - Take ~10 minutes on RTX 4050")
    logger.info("\nPurpose: Verify the entire pipeline works before full training")
    logger.info("=" * 80)
    
    # Override config for smoke test
    cfg.training.epochs = 10
    cfg.training.early_stopping.enabled = False
    cfg.wandb.enabled = False  # Disable W&B for smoke test
    cfg.num_workers = 0  # Avoid multiprocessing issues
    
    logger.info("\n📝 Smoke Test Configuration:")
    logger.info(f"  Epochs: {cfg.training.epochs}")
    logger.info(f"  Batch size: {cfg.dataset.batch_size}")
    logger.info(f"  Model: {cfg.model.name}")
    logger.info("")
    
    # Set seed
    set_seed(cfg.seed)
    
    # Device
    device = cfg.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    logger.info(f"Device: {device}")
    
    # Build dataloaders with smoke test mode
    logger.info("\n📊 Loading Data (Subset)...")
    train_loader, val_loader, dataset_info = build_dataloaders(
        cfg,
        smoke_test=True  # THIS IS THE KEY - uses only subset of data
    )
    
    logger.info(f"  Dataset: {dataset_info['name']}")
    logger.info(f"  Classes: 5 (subset)")
    logger.info(f"  Training batches: {len(train_loader)}")
    logger.info(f"  Validation batches: {len(val_loader)}")
    
    # Build model
    logger.info("\n🏗️  Building Model...")
    model = build_model(
        config=cfg.model,
        n_channels=dataset_info['n_channels'],
        n_classes=5,  # Smoke test uses only 5 classes
        input_length=dataset_info['sequence_length']
    )
    
    model_info = model.get_model_info()
    logger.info(f"  Model: {model_info['model_name']}")
    logger.info(f"  Parameters: {model_info['total_parameters']:,}")
    
    # Create experiment directory
    experiment_dir = Path("experiments/smoke_test")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Update config for 5 classes
    cfg.dataset.n_classes = 5
    
    # Build trainer
    logger.info("\n⚙️  Initializing Trainer...")
    trainer = SupervisedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        device=device,
        experiment_dir=experiment_dir,
        use_wandb=False
    )
    
    # Train
    logger.info("\n" + "=" * 80)
    logger.info("🚀 STARTING SMOKE TEST TRAINING")
    logger.info("=" * 80)
    
    try:
        results = trainer.train(epochs=cfg.training.epochs)
        
        logger.info("\n" + "=" * 80)
        logger.info("✅ SMOKE TEST PASSED!")
        logger.info("=" * 80)
        logger.info("\n📈 Final Results:")
        logger.info(f"  Training accuracy: {results['final_metrics']['final_train_acc']:.4f}")
        logger.info(f"  Validation accuracy: {results['final_metrics']['final_val_acc']:.4f}")
        logger.info(f"  Total epochs: {results['final_metrics']['total_epochs']}")
        logger.info("\n✨ Pipeline is working correctly!")
        logger.info("You can now run full training with: python scripts/train.py")
        
    except Exception as e:
        logger.error("\n" + "=" * 80)
        logger.error("❌ SMOKE TEST FAILED!")
        logger.error("=" * 80)
        logger.error(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    smoke_test()