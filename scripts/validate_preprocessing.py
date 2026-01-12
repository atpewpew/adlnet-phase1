"""
Validation and visualization script for preprocessed EMG data.

This script performs comprehensive validation of the preprocessing pipeline:
1. Data integrity checks
2. Statistical analysis
3. Visualization of preprocessing steps
4. Class balance analysis
5. Subject distribution analysis

Usage:
    python scripts/validate_preprocessing.py
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.config import PreprocessingConfig
from preprocessing.data_loader import EMAHADataLoader
from preprocessing.signal_processing import SignalProcessor
from preprocessing.normalization import Normalizer


class PreprocessingValidator:
    """
    Comprehensive validation of preprocessed EMG data.
    """
    
    def __init__(self, processed_data_path: str):
        """
        Initialize validator.
        
        Args:
            processed_data_path: Path to processed data directory
        """
        self.processed_data_path = Path(processed_data_path)
        
        # Load processed data
        self.train_data = None
        self.test_data = None
        self.stats = None
        self.config = None
        
        self._load_data()
    
    def _load_data(self):
        """Load preprocessed data and configuration."""
        print("Loading preprocessed data...")
        
        # Load train data
        train_path = self.processed_data_path / "train.npz"
        if not train_path.exists():
            raise FileNotFoundError(f"Train data not found: {train_path}")
        
        train_npz = np.load(train_path, allow_pickle=True)
        self.train_data = {
            'data': train_npz['data'],
            'labels': train_npz['labels'],
            'subject_ids': train_npz['subject_ids'],
            'trial_ids': train_npz['trial_ids']
        }
        
        # Load test data
        test_path = self.processed_data_path / "test.npz"
        if not test_path.exists():
            raise FileNotFoundError(f"Test data not found: {test_path}")
        
        test_npz = np.load(test_path, allow_pickle=True)
        self.test_data = {
            'data': test_npz['data'],
            'labels': test_npz['labels'],
            'subject_ids': test_npz['subject_ids'],
            'trial_ids': test_npz['trial_ids']
        }
        
        # Load stats
        stats_path = self.processed_data_path / "preprocessing_stats.npz"
        if stats_path.exists():
            self.stats = np.load(stats_path, allow_pickle=True)
        
        # Load config
        config_path = self.processed_data_path / "config.json"
        if config_path.exists():
            self.config = PreprocessingConfig.load(config_path)
        
        print("Data loaded successfully!")
        print(f"Train shape: {self.train_data['data'].shape}")
        print(f"Test shape: {self.test_data['data'].shape}")
    
    def validate_data_integrity(self):
        """Validate data integrity and consistency."""
        print("\n" + "="*60)
        print("DATA INTEGRITY VALIDATION")
        print("="*60)
        
        issues = []
        
        # Check shapes
        print("\n1. Shape Validation:")
        train_shape = self.train_data['data'].shape
        test_shape = self.test_data['data'].shape
        
        print(f"   Train data shape: {train_shape}")
        print(f"   Test data shape: {test_shape}")
        
        if len(train_shape) != 3:
            issues.append(f"Train data has wrong number of dimensions: {len(train_shape)} (expected 3)")
        
        if len(test_shape) != 3:
            issues.append(f"Test data has wrong number of dimensions: {len(test_shape)} (expected 3)")
        
        if train_shape[1] != test_shape[1]:
            issues.append(f"Channel mismatch: train={train_shape[1]}, test={test_shape[1]}")
        
        if train_shape[2] != test_shape[2]:
            issues.append(f"Window size mismatch: train={train_shape[2]}, test={test_shape[2]}")
        
        # Check labels
        print("\n2. Label Validation:")
        train_labels_unique = np.unique(self.train_data['labels'])
        test_labels_unique = np.unique(self.test_data['labels'])
        
        print(f"   Train unique labels: {len(train_labels_unique)}")
        print(f"   Test unique labels: {len(test_labels_unique)}")
        print(f"   Train label range: [{train_labels_unique.min()}, {train_labels_unique.max()}]")
        print(f"   Test label range: [{test_labels_unique.min()}, {test_labels_unique.max()}]")
        
        # Check if all classes present in both sets
        missing_in_test = set(train_labels_unique) - set(test_labels_unique)
        missing_in_train = set(test_labels_unique) - set(train_labels_unique)
        
        if missing_in_test:
            issues.append(f"Classes missing in test set: {missing_in_test}")
        
        if missing_in_train:
            issues.append(f"Classes missing in train set: {missing_in_train}")
        
        # Check for NaN or Inf
        print("\n3. NaN/Inf Validation:")
        train_has_nan = np.isnan(self.train_data['data']).any()
        train_has_inf = np.isinf(self.train_data['data']).any()
        test_has_nan = np.isnan(self.test_data['data']).any()
        test_has_inf = np.isinf(self.test_data['data']).any()
        
        print(f"   Train has NaN: {train_has_nan}")
        print(f"   Train has Inf: {train_has_inf}")
        print(f"   Test has NaN: {test_has_nan}")
        print(f"   Test has Inf: {test_has_inf}")
        
        if train_has_nan:
            issues.append("Train data contains NaN values")
        if train_has_inf:
            issues.append("Train data contains Inf values")
        if test_has_nan:
            issues.append("Test data contains NaN values")
        if test_has_inf:
            issues.append("Test data contains Inf values")
        
        # Check metadata consistency
        print("\n4. Metadata Consistency:")
        for split_name, data in [("Train", self.train_data), ("Test", self.test_data)]:
            n_windows = len(data['data'])
            n_labels = len(data['labels'])
            n_subjects = len(data['subject_ids'])
            n_trials = len(data['trial_ids'])
            
            print(f"   {split_name}:")
            print(f"     Windows: {n_windows}")
            print(f"     Labels: {n_labels}")
            print(f"     Subject IDs: {n_subjects}")
            print(f"     Trial IDs: {n_trials}")
            
            if not (n_windows == n_labels == n_subjects == n_trials):
                issues.append(f"{split_name} metadata length mismatch")
        
        # Check train/test subject overlap (for trial-based split)
        train_subjects = set(self.train_data['subject_ids'])
        test_subjects = set(self.test_data['subject_ids'])
        
        print(f"\n5. Subject Distribution:")
        print(f"   Unique subjects in train: {len(train_subjects)}")
        print(f"   Unique subjects in test: {len(test_subjects)}")
        print(f"   Subject overlap: {len(train_subjects & test_subjects)}")
        
        # Check trial IDs
        train_trials = set(self.train_data['trial_ids'])
        test_trials = set(self.test_data['trial_ids'])
        
        print(f"\n6. Trial Distribution:")
        print(f"   Train trial IDs: {sorted(train_trials)}")
        print(f"   Test trial IDs: {sorted(test_trials)}")
        
        trial_overlap = train_trials & test_trials
        if trial_overlap:
            issues.append(f"Trial ID overlap between train/test: {trial_overlap}")
        
        # Summary
        print("\n" + "="*60)
        if issues:
            print("⚠️  ISSUES FOUND:")
            for i, issue in enumerate(issues, 1):
                print(f"   {i}. {issue}")
        else:
            print("✓ All integrity checks passed!")
        print("="*60)
        
        return issues
    
    def analyze_class_distribution(self):
        """Analyze and visualize class distribution."""
        print("\n" + "="*60)
        print("CLASS DISTRIBUTION ANALYSIS")
        print("="*60)
        
        # Count samples per class
        train_counts = Counter(self.train_data['labels'])
        test_counts = Counter(self.test_data['labels'])
        
        # Get all classes
        all_classes = sorted(set(train_counts.keys()) | set(test_counts.keys()))
        
        print(f"\nTotal classes: {len(all_classes)}")
        print(f"Class range: {min(all_classes)} to {max(all_classes)}")
        
        # Calculate statistics
        train_values = [train_counts.get(c, 0) for c in all_classes]
        test_values = [test_counts.get(c, 0) for c in all_classes]
        
        print(f"\nTrain samples per class:")
        print(f"  Min: {min(train_values)}")
        print(f"  Max: {max(train_values)}")
        print(f"  Mean: {np.mean(train_values):.1f}")
        print(f"  Std: {np.std(train_values):.1f}")
        print(f"  Imbalance ratio: {max(train_values) / (min(train_values) + 1e-10):.2f}")
        
        print(f"\nTest samples per class:")
        print(f"  Min: {min(test_values)}")
        print(f"  Max: {max(test_values)}")
        print(f"  Mean: {np.mean(test_values):.1f}")
        print(f"  Std: {np.std(test_values):.1f}")
        print(f"  Imbalance ratio: {max(test_values) / (min(test_values) + 1e-10):.2f}")
        
        # Detailed table
        print("\n" + "-"*60)
        print(f"{'Class':<8} {'Train':<12} {'Test':<12} {'Total':<12}")
        print("-"*60)
        
        for cls in all_classes:
            train_c = train_counts.get(cls, 0)
            test_c = test_counts.get(cls, 0)
            total_c = train_c + test_c
            print(f"{cls:<8} {train_c:<12} {test_c:<12} {total_c:<12}")
        
        print("-"*60)
        print(f"{'Total':<8} {sum(train_values):<12} {sum(test_values):<12} {sum(train_values) + sum(test_values):<12}")
        print("-"*60)
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Train distribution
        axes[0, 0].bar(all_classes, train_values, color='steelblue', alpha=0.7)
        axes[0, 0].set_xlabel('Class Label')
        axes[0, 0].set_ylabel('Number of Windows')
        axes[0, 0].set_title('Training Set: Class Distribution')
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Test distribution
        axes[0, 1].bar(all_classes, test_values, color='coral', alpha=0.7)
        axes[0, 1].set_xlabel('Class Label')
        axes[0, 1].set_ylabel('Number of Windows')
        axes[0, 1].set_title('Test Set: Class Distribution')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Combined comparison
        x = np.arange(len(all_classes))
        width = 0.35
        axes[1, 0].bar(x - width/2, train_values, width, label='Train', color='steelblue', alpha=0.7)
        axes[1, 0].bar(x + width/2, test_values, width, label='Test', color='coral', alpha=0.7)
        axes[1, 0].set_xlabel('Class Label')
        axes[1, 0].set_ylabel('Number of Windows')
        axes[1, 0].set_title('Train vs Test: Class Distribution')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(all_classes)
        axes[1, 0].legend()
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Percentage distribution
        train_pct = [v / sum(train_values) * 100 for v in train_values]
        test_pct = [v / sum(test_values) * 100 for v in test_values]
        
        axes[1, 1].bar(x - width/2, train_pct, width, label='Train', color='steelblue', alpha=0.7)
        axes[1, 1].bar(x + width/2, test_pct, width, label='Test', color='coral', alpha=0.7)
        axes[1, 1].set_xlabel('Class Label')
        axes[1, 1].set_ylabel('Percentage (%)')
        axes[1, 1].set_title('Train vs Test: Percentage Distribution')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(all_classes)
        axes[1, 1].legend()
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.processed_data_path / "validation_class_distribution.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Class distribution plot saved to: {output_path}")
        
        plt.close()
    
    def analyze_subject_distribution(self):
        """Analyze distribution of samples across subjects."""
        print("\n" + "="*60)
        print("SUBJECT DISTRIBUTION ANALYSIS")
        print("="*60)
        
        # Count samples per subject
        train_subject_counts = Counter(self.train_data['subject_ids'])
        test_subject_counts = Counter(self.test_data['subject_ids'])
        
        all_subjects = sorted(set(train_subject_counts.keys()) | set(test_subject_counts.keys()))
        
        print(f"\nTotal subjects: {len(all_subjects)}")
        
        # Statistics
        train_values = [train_subject_counts.get(s, 0) for s in all_subjects]
        test_values = [test_subject_counts.get(s, 0) for s in all_subjects]
        
        print(f"\nTrain samples per subject:")
        print(f"  Min: {min(train_values)}")
        print(f"  Max: {max(train_values)}")
        print(f"  Mean: {np.mean(train_values):.1f}")
        print(f"  Std: {np.std(train_values):.1f}")
        
        print(f"\nTest samples per subject:")
        print(f"  Min: {min(test_values)}")
        print(f"  Max: {max(test_values)}")
        print(f"  Mean: {np.mean(test_values):.1f}")
        print(f"  Std: {np.std(test_values):.1f}")
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        x = np.arange(len(all_subjects))
        width = 0.35
        
        axes[0].bar(x - width/2, train_values, width, label='Train', color='steelblue', alpha=0.7)
        axes[0].bar(x + width/2, test_values, width, label='Test', color='coral', alpha=0.7)
        axes[0].set_xlabel('Subject ID')
        axes[0].set_ylabel('Number of Windows')
        axes[0].set_title('Samples per Subject')
        axes[0].set_xticks(x[::2])  # Show every other subject ID
        axes[0].set_xticklabels([all_subjects[i] for i in range(0, len(all_subjects), 2)])
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # Per-subject, per-class distribution for train set
        subject_class_matrix = np.zeros((len(all_subjects), len(np.unique(self.train_data['labels']))))
        
        for subj_idx, subj_id in enumerate(all_subjects):
            mask = self.train_data['subject_ids'] == subj_id
            labels = self.train_data['labels'][mask]
            for label in labels:
                subject_class_matrix[subj_idx, label] += 1
        
        im = axes[1].imshow(subject_class_matrix.T, aspect='auto', cmap='YlOrRd')
        axes[1].set_xlabel('Subject ID')
        axes[1].set_ylabel('Class Label')
        axes[1].set_title('Train Set: Samples per Subject per Class')
        axes[1].set_xticks(np.arange(0, len(all_subjects), 5))
        axes[1].set_xticklabels([all_subjects[i] for i in range(0, len(all_subjects), 5)])
        plt.colorbar(im, ax=axes[1], label='Number of Windows')
        
        plt.tight_layout()
        
        output_path = self.processed_data_path / "validation_subject_distribution.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Subject distribution plot saved to: {output_path}")
        
        plt.close()
    
    def visualize_preprocessing_steps(self):
        """Visualize the effect of each preprocessing step on raw signal."""
        print("\n" + "="*60)
        print("PREPROCESSING STEPS VISUALIZATION")
        print("="*60)
        
        if self.config is None:
            print("⚠️  Config not found, skipping visualization")
            return
        
        # Load a sample raw trial
        try:
            raw_data_path = Path(self.config.raw_data_path)
            loader = EMAHADataLoader(str(raw_data_path))
            
            # Load first available trial
            sample_subject = 1
            sample_activity = 1
            sample_trial = 1
            
            print(f"\nLoading sample: Subject {sample_subject}, Activity {sample_activity}, Trial {sample_trial}")
            
            raw_signal, markers = loader.load_trial(sample_subject, sample_activity, sample_trial)
            
            print(f"Raw signal shape: {raw_signal.shape}")
            
            # Apply each preprocessing step
            processor = SignalProcessor()
            normalizer = Normalizer()
            
            # Step 1: Bandpass filter
            if self.config.apply_bandpass:
                filtered = processor.bandpass_filter(
                    raw_signal,
                    self.config.sampling_rate,
                    self.config.bandpass_low,
                    self.config.bandpass_high,
                    self.config.bandpass_order
                )
            else:
                filtered = raw_signal.copy()
            
            # Step 2: Wavelet denoise
            if self.config.apply_wavelet_denoising:
                denoised = processor.wavelet_denoise(
                    filtered,
                    self.config.wavelet_name,
                    self.config.wavelet_level,
                    self.config.wavelet_threshold_mode,
                    self.config.wavelet_threshold_method
                )
            else:
                denoised = filtered.copy()
            
            # Step 3: Normalization
            if self.config.normalization_method != 'none':
                normalized, _ = normalizer.normalize(
                    denoised,
                    method=self.config.normalization_method,
                    mu=self.config.mu_law_mu if self.config.normalization_method == 'mu_law' else None,
                    per_channel=True
                )
            else:
                normalized = denoised.copy()
            
            # Visualize
            n_channels = raw_signal.shape[0]
            fig, axes = plt.subplots(n_channels, 4, figsize=(20, 3*n_channels))
            
            if n_channels == 1:
                axes = axes[np.newaxis, :]
            
            time_ms = np.arange(raw_signal.shape[1]) / self.config.sampling_rate * 1000
            
            steps = [
                ('Raw Signal', raw_signal),
                ('Bandpass Filtered', filtered),
                ('Wavelet Denoised', denoised),
                (f'{self.config.normalization_method.title()} Normalized', normalized)
            ]
            
            for ch in range(n_channels):
                for step_idx, (step_name, signal) in enumerate(steps):
                    ax = axes[ch, step_idx]
                    ax.plot(time_ms, signal[ch], linewidth=0.5)
                    ax.set_ylabel(f'Channel {ch+1}')
                    ax.grid(alpha=0.3)
                    
                    if ch == 0:
                        ax.set_title(step_name)
                    
                    if ch == n_channels - 1:
                        ax.set_xlabel('Time (ms)')
            
            plt.suptitle(f'Preprocessing Steps: Subject {sample_subject}, Activity {sample_activity}, Trial {sample_trial}', 
                        fontsize=14, y=1.00)
            plt.tight_layout()
            
            output_path = self.processed_data_path / "validation_preprocessing_steps.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Preprocessing steps visualization saved to: {output_path}")
            
            plt.close()
            
        except Exception as e:
            print(f"⚠️  Could not visualize preprocessing steps: {e}")
    
    def visualize_sample_windows(self):
        """Visualize random sample windows from train and test sets."""
        print("\n" + "="*60)
        print("SAMPLE WINDOWS VISUALIZATION")
        print("="*60)
        
        # Select random samples
        n_samples = 6
        train_indices = np.random.choice(len(self.train_data['data']), n_samples, replace=False)
        test_indices = np.random.choice(len(self.test_data['data']), n_samples, replace=False)
        
        fig, axes = plt.subplots(4, n_samples, figsize=(20, 10))
        
        n_channels = self.train_data['data'].shape[1]
        window_size = self.train_data['data'].shape[2]
        time_ms = np.arange(window_size) / self.config.sampling_rate * 1000 if self.config else np.arange(window_size)
        
        # Plot train samples (top 2 rows)
        for col, idx in enumerate(train_indices):
            window = self.train_data['data'][idx]
            label = self.train_data['labels'][idx]
            subject = self.train_data['subject_ids'][idx]
            
            # Plot all channels overlaid
            ax_overlay = axes[0, col]
            for ch in range(n_channels):
                ax_overlay.plot(time_ms, window[ch], linewidth=0.5, label=f'Ch{ch+1}')
            ax_overlay.set_title(f'Train: Class {label}, Subj {subject}', fontsize=9)
            ax_overlay.grid(alpha=0.3)
            if col == 0:
                ax_overlay.set_ylabel('All Channels\n(Overlay)')
                ax_overlay.legend(fontsize=7, loc='upper right')
            
            # Plot first channel only
            ax_single = axes[1, col]
            ax_single.plot(time_ms, window[0], linewidth=0.5, color='steelblue')
            ax_single.grid(alpha=0.3)
            if col == 0:
                ax_single.set_ylabel('Channel 1')
        
        # Plot test samples (bottom 2 rows)
        for col, idx in enumerate(test_indices):
            window = self.test_data['data'][idx]
            label = self.test_data['labels'][idx]
            subject = self.test_data['subject_ids'][idx]
            
            # Plot all channels overlaid
            ax_overlay = axes[2, col]
            for ch in range(n_channels):
                ax_overlay.plot(time_ms, window[ch], linewidth=0.5, label=f'Ch{ch+1}')
            ax_overlay.set_title(f'Test: Class {label}, Subj {subject}', fontsize=9)
            ax_overlay.grid(alpha=0.3)
            if col == 0:
                ax_overlay.set_ylabel('All Channels\n(Overlay)')
                ax_overlay.legend(fontsize=7, loc='upper right')
            
            # Plot first channel only
            ax_single = axes[3, col]
            ax_single.plot(time_ms, window[0], linewidth=0.5, color='coral')
            ax_single.set_xlabel('Time (ms)' if self.config else 'Samples')
            ax_single.grid(alpha=0.3)
            if col == 0:
                ax_single.set_ylabel('Channel 1')
        
        plt.suptitle('Random Sample Windows', fontsize=14)
        plt.tight_layout()
        
        output_path = self.processed_data_path / "validation_sample_windows.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Sample windows visualization saved to: {output_path}")
        
        plt.close()
    
    def analyze_signal_statistics(self):
        """Analyze statistical properties of processed signals."""
        print("\n" + "="*60)
        print("SIGNAL STATISTICS ANALYSIS")
        print("="*60)
        
        def compute_stats(data):
            """Compute statistics for data."""
            return {
                'mean': np.mean(data),
                'std': np.std(data),
                'min': np.min(data),
                'max': np.max(data),
                'median': np.median(data),
                'q25': np.percentile(data, 25),
                'q75': np.percentile(data, 75)
            }
        
        # Overall statistics
        print("\nOverall Statistics:")
        print("\nTrain Set:")
        train_stats = compute_stats(self.train_data['data'])
        for key, value in train_stats.items():
            print(f"  {key}: {value:.6f}")
        
        print("\nTest Set:")
        test_stats = compute_stats(self.test_data['data'])
        for key, value in test_stats.items():
            print(f"  {key}: {value:.6f}")
        
        # Per-channel statistics
        n_channels = self.train_data['data'].shape[1]
        
        print(f"\nPer-Channel Statistics (Train):")
        print(f"{'Channel':<10} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}")
        print("-" * 58)
        
        for ch in range(n_channels):
            ch_data = self.train_data['data'][:, ch, :]
            ch_stats = compute_stats(ch_data)
            print(f"Ch {ch+1:<7} {ch_stats['mean']:<12.6f} {ch_stats['std']:<12.6f} "
                  f"{ch_stats['min']:<12.6f} {ch_stats['max']:<12.6f}")
        
        # Visualize distributions
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Train data distribution
        train_flat = self.train_data['data'].flatten()
        axes[0, 0].hist(train_flat[::100], bins=100, alpha=0.7, color='steelblue', edgecolor='black')
        axes[0, 0].set_xlabel('Value')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Train Data: Value Distribution')
        axes[0, 0].set_yscale('log')
        axes[0, 0].grid(alpha=0.3)
        
        # Test data distribution
        test_flat = self.test_data['data'].flatten()
        axes[0, 1].hist(test_flat[::100], bins=100, alpha=0.7, color='coral', edgecolor='black')
        axes[0, 1].set_xlabel('Value')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Test Data: Value Distribution')
        axes[0, 1].set_yscale('log')
        axes[0, 1].grid(alpha=0.3)
        
        # Per-channel box plots (train)
        train_channel_data = [self.train_data['data'][:, ch, :].flatten() for ch in range(n_channels)]
        bp1 = axes[1, 0].boxplot(train_channel_data, tick_labels=[f'Ch{i+1}' for i in range(n_channels)])
        axes[1, 0].set_xlabel('Channel')
        axes[1, 0].set_ylabel('Value')
        axes[1, 0].set_title('Train Data: Per-Channel Distribution')
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Per-channel box plots (test)
        test_channel_data = [self.test_data['data'][:, ch, :].flatten() for ch in range(n_channels)]
        bp2 = axes[1, 1].boxplot(test_channel_data, tick_labels=[f'Ch{i+1}' for i in range(n_channels)])
        axes[1, 1].set_xlabel('Channel')
        axes[1, 1].set_ylabel('Value')
        axes[1, 1].set_title('Test Data: Per-Channel Distribution')
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        output_path = self.processed_data_path / "validation_signal_statistics.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Signal statistics plot saved to: {output_path}")
        
        plt.close()
    
    def generate_report(self):
        """Generate comprehensive validation report."""
        print("\n" + "="*60)
        print("GENERATING VALIDATION REPORT")
        print("="*60)
        
        report_path = self.processed_data_path / "validation_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("EMAHA-DB1 PREPROCESSING VALIDATION REPORT\n")
            f.write("="*60 + "\n\n")
            
            # Dataset info
            f.write("DATASET INFORMATION\n")
            f.write("-"*60 + "\n")
            f.write(f"Processed data path: {self.processed_data_path}\n")
            f.write(f"Train samples: {len(self.train_data['data'])}\n")
            f.write(f"Test samples: {len(self.test_data['data'])}\n")
            f.write(f"Train shape: {self.train_data['data'].shape}\n")
            f.write(f"Test shape: {self.test_data['data'].shape}\n\n")
            
            # Configuration
            if self.config:
                f.write("PREPROCESSING CONFIGURATION\n")
                f.write("-"*60 + "\n")
                f.write(str(self.config) + "\n\n")
            
            # Class distribution
            f.write("CLASS DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            train_counts = Counter(self.train_data['labels'])
            test_counts = Counter(self.test_data['labels'])
            
            all_classes = sorted(set(train_counts.keys()) | set(test_counts.keys()))
            
            f.write(f"{'Class':<8} {'Train':<12} {'Test':<12} {'Total':<12}\n")
            f.write("-"*60 + "\n")
            
            for cls in all_classes:
                train_c = train_counts.get(cls, 0)
                test_c = test_counts.get(cls, 0)
                total_c = train_c + test_c
                f.write(f"{cls:<8} {train_c:<12} {test_c:<12} {total_c:<12}\n")
            
            f.write("\n")
            
            # Subject distribution
            f.write("SUBJECT DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            train_subjects = sorted(set(self.train_data['subject_ids']))
            test_subjects = sorted(set(self.test_data['subject_ids']))
            
            f.write(f"Unique subjects in train: {len(train_subjects)}\n")
            f.write(f"Unique subjects in test: {len(test_subjects)}\n")
            f.write(f"Subject IDs: {train_subjects}\n\n")
            
            # Trial distribution
            f.write("TRIAL DISTRIBUTION\n")
            f.write("-"*60 + "\n")
            train_trials = sorted(set(self.train_data['trial_ids']))
            test_trials = sorted(set(self.test_data['trial_ids']))
            
            f.write(f"Train trial IDs: {train_trials}\n")
            f.write(f"Test trial IDs: {test_trials}\n\n")
            
            # Signal statistics
            f.write("SIGNAL STATISTICS\n")
            f.write("-"*60 + "\n")
            f.write("Train set:\n")
            f.write(f"  Mean: {np.mean(self.train_data['data']):.6f}\n")
            f.write(f"  Std: {np.std(self.train_data['data']):.6f}\n")
            f.write(f"  Min: {np.min(self.train_data['data']):.6f}\n")
            f.write(f"  Max: {np.max(self.train_data['data']):.6f}\n\n")
            
            f.write("Test set:\n")
            f.write(f"  Mean: {np.mean(self.test_data['data']):.6f}\n")
            f.write(f"  Std: {np.std(self.test_data['data']):.6f}\n")
            f.write(f"  Min: {np.min(self.test_data['data']):.6f}\n")
            f.write(f"  Max: {np.max(self.test_data['data']):.6f}\n\n")
            
            f.write("="*60 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*60 + "\n")
        
        print(f"\n✓ Validation report saved to: {report_path}")
    
    def run_all_validations(self):
        """Run all validation checks and visualizations."""
        print("\n" + "🔍 "*20)
        print("STARTING COMPREHENSIVE VALIDATION")
        print("🔍 "*20)
        
        # 1. Integrity checks
        self.validate_data_integrity()
        
        # 2. Class distribution
        self.analyze_class_distribution()
        
        # 3. Subject distribution
        self.analyze_subject_distribution()
        
        # 4. Preprocessing visualization
        self.visualize_preprocessing_steps()
        
        # 5. Sample windows
        self.visualize_sample_windows()
        
        # 6. Signal statistics
        self.analyze_signal_statistics()
        
        # 7. Generate report
        self.generate_report()
        
        print("\n" + "✓ "*20)
        print("VALIDATION COMPLETE!")
        print("✓ "*20)
        print(f"\nAll outputs saved to: {self.processed_data_path}")


def main():
    """Run validation."""
    
    # Path to processed data - default to EMAHA-DB1
    # Assuming script run from phase1/scripts or phase1
    # Try to locate data/processed relative to script
    processed_data_path = Path(__file__).parents[2] / "data" / "processed" / "EMAHA-DB1"
    
    if not processed_data_path.exists():
        # Fallback for DB4 if DB1 doesn't exist
        processed_data_path = Path(__file__).parents[2] / "data" / "processed" / "EMAHA-DB4"
    
    print(f"Validating data in: {processed_data_path}")
    
    # Create validator
    validator = PreprocessingValidator(str(processed_data_path))
    
    # Run all validations
    validator.run_all_validations()


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Set plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    main()