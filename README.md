# EMG Foundation Model - Phase 1

This repository contains the Phase 1 implementation of the EMG Foundation Model, focusing on a **CNN + Transformer Encoder** architecture for EMG-based gesture recognition. The model is evaluated on the EMAHA-DB1 and EMAHA-DB4 datasets.

## 📂 Directory Structure

The codebase is organized to separate configuration, modeling, and execution logic. This is the structure you should see in the repository:

```bash
phase1/
├── configs/                  # Hydra configuration files
│   ├── dataset/              # Dataset-specific configs (EMAHA-DB1, DB4)
│   ├── model/                # Model architecture configs
│   └── training/             # Training hyperparameters
│   └── config.yaml           # Main entry point configuration
├── datasets/                 # PyTorch Dataset implementations
│   ├── base_dataset.py       # Abstract base class
│   ├── emaha_dataset.py      # Standard trial-based dataset
│   ├── loso_dataset.py       # Leave-One-Subject-Out (LOSO) wrapper
│   └── transforms.py         # Data augmentation
├── models/                   # Neural Network Architectures
│   ├── architectures/        # Core model definitions (CNN+Transformer)
│   ├── components/           # Reusable blocks (Attention, Fusion, etc.)
│   └── factory.py            # Model instantiation logic
├── preprocessing/            # Signal Processing Pipeline
│   ├── config.py             # Preprocessing settings
│   ├── pipeline.py           # Main orchestration
│   └── signal_processing.py  # Filtering, denoising, etc.
├── scripts/                  # Entry points
│   ├── train.py              # Main training script
│   ├── evaluate.py           # Evaluation script
│   └── preprocess_*.py       # Dataset preprocessing scripts
├── tests/                    # Unit tests for verification
├── trainers/                 # Training loop & Validation logic
│   ├── supervised_trainer.py # Main training loop
│   └── callbacks.py          # Training callbacks
├── utils/                    # Utilities (logging, seeding, etc.)
└── requirements.txt          # Python dependencies
```

## 🚀 Getting Started

### 1. Installation

1. Create a Python environment (Python 3.9+ recommended):
   ```bash
   conda create -n emg_phase1 python=3.9
   conda activate emg_phase1
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 2. Data Preparation

The code expects the `data` directory to be a **sibling** of the repository folder.
For example, if you clone this repo into a folder named `phase1`, your workspace should look like this:

```
workspace/
├── phase1/           # (This Repository)
│   ├── scripts/
│   ├── configs/
│   └── ...
└── data/             # (Data Folder)
    ├── raw/
    │   └── EMAHA-DB1/
    │       ├── Subject_01/
    │       ├── ...
    │       └── Subject_25/
    └── processed/
        └── EMAHA-DB1/ (Generated automatically)
```

Ensure your raw data is placed in `../data/raw`.

### 3. Preprocessing

Run the preprocessing pipeline to generate normalized `.npz` files (Train/Test splits).

**For Leave-One-Subject-Out (LOSO):**
```bash
python scripts/preprocess_emaha_db1_loso.py
```
*Outputs `train.npz` and `test.npz` to `../data/processed/EMAHA-DB1/`.*

### 4. Training

To train the **CNN + Transformer** model (Full Multimodal configuration) using the LOSO dataset:

```bash
python scripts/train.py dataset=emaha_db1_loso model=multimodal_full training=full
```

**Common Flags:**
- `dataset.test_subject_id=10`: Change the test subject (requires correct preprocessing).
- `training.epochs=50`: Overwrite epoch count.
- `wandb.enabled=true`: Enable Weights & Biases logging (disabled by default).

### 5. Debugging & Verification

To verify the setup without running a full training job, run a dry-run:

```bash
python scripts/train.py training.epochs=1 +training.dry_run=true
```

## 🧪 Architecture

The core model logic is located in `models/architectures/multimodal_net.py` and `models/architectures/cnn_transformer.py`.
- **Input**: Raw EMG window + STFT Spectrogram (if multimodal).
- **Encoder**: Multi-scale CNN branches -> Fusion -> Transformer Encoder.
- **Output**: Class probabilities.
