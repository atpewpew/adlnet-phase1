"""
Standardized preprocessing pipeline for the EMAHA-DB4 dataset.
This script encapsulates the logic from the user's notebook, applies
the successful DB1 processing chain (Bandpass + Wavelet + Z-score),
and ensures the output format is identical to the project's standard.
"""

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.signal as sps
import pywt
from pathlib import Path
from typing import Dict
import logging
import json
from tqdm import tqdm

logger = logging.getLogger(__name__)

class SubjectZScoreNormalizer:
    """
    Performs subject-specific Z-score normalization, with a configurable
    per-channel option.
    """
    def __init__(self, per_channel: bool = True):
        self.stats = {}
        self.per_channel = per_channel
        logger.info(f"Z-Score Normalizer initialized. Per-channel mode: {self.per_channel}")

    def fit(self, train_data: np.ndarray, train_subject_ids: np.ndarray):
        logger.info("Fitting Z-score normalizer on training data...")
        unique_subjects = np.unique(train_subject_ids)
        for subject_id in unique_subjects:
            subject_indices = np.where(train_subject_ids == subject_id)[0]
            if len(subject_indices) == 0: continue
            subject_data = train_data[subject_indices]
            
            if self.per_channel:
                mean = np.mean(subject_data, axis=(0, 2))
                std = np.std(subject_data, axis=(0, 2))
            else:
                mean, std = np.mean(subject_data), np.std(subject_data)

            if isinstance(std, np.ndarray):
                std[std < 1e-8] = 1.0
            elif std < 1e-8:
                std = 1.0
            self.stats[subject_id] = {'mean': mean, 'std': std}
        logger.info(f"Computed normalization stats for {len(unique_subjects)} subjects.")

    def transform(self, data: np.ndarray, subject_ids: np.ndarray) -> np.ndarray:
        logger.info(f"Transforming data of shape {data.shape}...")
        normalized_data = np.zeros_like(data, dtype=np.float32)
        for subject_id in np.unique(subject_ids):
            stats = self.stats.get(subject_id)
            if stats is None:
                logger.warning(f"Stats for subject {subject_id} not found. Using first available stats as fallback.")
                stats = next(iter(self.stats.values()), {'mean': 0.0, 'std': 1.0})
            
            subject_indices = np.where(subject_ids == subject_id)[0]
            if len(subject_indices) == 0: continue
            
            mean, std = stats['mean'], stats['std']
            if self.per_channel:
                mean, std = mean.reshape(1, -1, 1), std.reshape(1, -1, 1)
            
            normalized_data[subject_indices] = (data[subject_indices] - mean) / std
        logger.info("Transformation complete.")
        return normalized_data

    def get_stats(self) -> Dict:
        return self.stats


class PreprocessingPipelineDB4:
    def __init__(self, config: Dict):
        self.config = config
        self.root_dir = Path(config['root_dir'])
        self.mov_idx_csv = self.root_dir / config['mov_idx_csv']
        self.out_dir = self.root_dir / config['out_dir']
        self.out_dir.mkdir(parents=True, exist_ok=True)
        
        self.train_out_path = self.out_dir / "train.npz"
        self.test_out_path = self.out_dir / "test.npz"
        self.stats_out_path = self.out_dir / "preprocessing_stats.npz"
        self.config_json_path = self.out_dir / "config.json"

    def run(self):
        logger.info("--- Starting EMAHA-DB4 Standardized Preprocessing Pipeline ---")
        try:
            df = pd.read_csv(self.mov_idx_csv)
            df = df[df["split"].isin(["train", "test"])].reset_index(drop=True)
            df['subject_id'] = df['subject'].str.extract('(\d+)').astype(int)

            window_counts = self._calculate_window_counts(df)
            if sum(window_counts.values()) == 0:
                raise ValueError("No windows to be generated. Check paths and parameters.")

            memmaps = self._create_memmaps(window_counts)
            self._process_and_fill_memmaps(df, memmaps)
            
            logger.info("Flushing memmaps to disk before normalization.")
            for memmap_array in memmaps.values():
                if hasattr(memmap_array, 'flush'):
                    memmap_array.flush()

            normalizer = self._normalize_data(memmaps)
            self._save_npz_files(memmaps)
            self._save_stats_and_config(normalizer, df, memmaps)
        finally:
            self._cleanup()
        logger.info("--- Pipeline finished successfully! ---")

    def _length_of_movement(self, mat_path, movement_index):
        mat = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        rec_key = next((k for k in mat.keys() if not k.startswith("__")), None)
        if rec_key is None: return 0
        rec = mat[rec_key]
        movements = getattr(rec, "movements", None)
        if movements is None and isinstance(rec, dict): movements = rec.get("movements", None)
        if movements is None: return 0
        if not isinstance(movements, (list, tuple, np.ndarray)): movements = [movements]
        mv = movements[int(movement_index)]
        try:
            ch1 = mv.sources.signals.signal_1
            return int(np.asarray(getattr(ch1, "data", ch1)).squeeze().size)
        except Exception:
            if isinstance(mv, dict):
                sigs = mv.get("sources", {}).get("signals", {})
                ch1 = sigs.get("signal_1") if isinstance(sigs, dict) else None
                if ch1 is not None:
                    try: return int(np.asarray(ch1).squeeze().size)
                    except Exception: pass
        return 0

    def _extract_full_signal(self, mat_path, movement_index):
        mat = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        rec_key = next((k for k in mat.keys() if not k.startswith("__")), None)
        if rec_key is None: raise RuntimeError("No record key")
        rec = mat[rec_key]
        movements = getattr(rec, "movements", None)
        if movements is None and isinstance(rec, dict): movements = rec.get("movements")
        if not isinstance(movements, (list, tuple, np.ndarray)): movements = [movements]
        mv = movements[int(movement_index)]
        sigs = getattr(mv, "sources", {}).signals if hasattr(mv, "sources") else mv.get("sources", {}).get("signals", {})
        if sigs is None: raise RuntimeError("No signals found")
        chans = []
        for ch in range(1, 6):
            attr = f"signal_{ch}"
            ch_obj = getattr(sigs, attr, sigs.get(attr) if isinstance(sigs, dict) else None)
            if ch_obj is None: raise RuntimeError(f"channel {ch} missing")
            arr = np.asarray(getattr(ch_obj, "data", ch_obj)).squeeze()
            if arr.ndim > 1: arr = arr.reshape(-1)
            chans.append(arr.astype(np.float32))
        minl = min(c.shape[0] for c in chans)
        return np.stack([c[:minl] for c in chans], axis=0)

    def _bandpass_filter(self, sig, sr):
        low, high, order = self.config['filter_low'], self.config['filter_high'], 4
        sos = sps.butter(order, [low, high], btype='band', fs=sr, output='sos')
        return sps.sosfiltfilt(sos, sig, axis=1)

    def _wavelet_denoise(self, sig):
        denoised_sig = np.zeros_like(sig)
        for i in range(sig.shape[0]):
            channel_data = sig[i, :]
            if np.std(channel_data) < 1e-8:
                denoised_sig[i, :] = channel_data; continue
            coeffs = pywt.wavedec(channel_data, self.config['wavelet_name'], level=self.config['wavelet_level'])
            sigma = np.median(np.abs(coeffs[-1])) / 0.6745
            threshold = sigma * np.sqrt(2 * np.log(len(channel_data)))
            coeffs[1:] = (pywt.threshold(c, value=threshold, mode='soft') for c in coeffs[1:])
            denoised_sig[i, :] = pywt.waverec(coeffs, self.config['wavelet_name'])
        return denoised_sig

    def _downsample_signal(self, sig):
        original_sr, target_sr = self.config['original_sampling_rate'], self.config['sampling_rate']
        if original_sr == target_sr: return sig
        downsample_factor = int(original_sr / target_sr)
        return sps.decimate(sig, downsample_factor, axis=1, ftype='iir', zero_phase=True).astype(np.float32)

    def _preprocess_signal(self, signals):
        s_4000hz = signals.astype(np.float32, copy=False)
        filtered = self._bandpass_filter(s_4000hz, sr=self.config['original_sampling_rate'])
        denoised = self._wavelet_denoise(filtered)
        return self._downsample_signal(denoised)

    def _expected_windows(self, n_samples):
        win, step = self.config['window_samples'], self.config['step_samples']
        return ((n_samples - win) // step) + 1 if n_samples >= win else 0

    def _calculate_window_counts(self, df: pd.DataFrame):
        logger.info("Step 1: Calculating total window counts...")
        counts = {"train": 0, "test": 0}
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Counting Windows"):
            path = self.root_dir / row["filepath"].replace('..\\..\\..\\data\\raw\\', 'raw\\')
            if not path.exists(): continue
            n_samples_orig = self._length_of_movement(path, int(row["movement_index"]))
            n_samples_down = n_samples_orig // (self.config['original_sampling_rate'] // self.config['sampling_rate'])
            counts[row["split"]] += self._expected_windows(n_samples_down)
        logger.info(f"Calculated window counts: {counts}")
        return counts

    def _create_memmaps(self, window_counts: Dict[str, int]):
        logger.info("Step 2: Creating memmap arrays...")
        memmaps = {}
        for split in ["train", "test"]:
            if window_counts[split] > 0:
                shape = (window_counts[split], self.config['n_channels'], self.config['window_samples'])
                for key in ['data', 'labels', 'subjects', 'trials']:
                    dtype = np.float32 if key == 'data' else np.int64
                    memmaps[f'{key}_{split}'] = np.lib.format.open_memmap(self.out_dir/f"{split}_{key}.mmap", 'w+', dtype, shape if key == 'data' else (window_counts[split],))
        return memmaps

    def _process_and_fill_memmaps(self, df: pd.DataFrame, memmaps: Dict):
        logger.info("Step 3: Processing movements and filling memmaps...")
        pos = {"train": 0, "test": 0}
        label_map = {lbl: i for i, lbl in enumerate(sorted(df["base_label"].unique()))}
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing Movements"):
            try:
                matpath = self.root_dir / row["filepath"].replace('..\\..\\..\\data\\raw\\', 'raw\\')
                if not matpath.exists(): continue
                sig = self._extract_full_signal(matpath, int(row["movement_index"]))
                pre = self._preprocess_signal(sig)
                
                win, step, split = self.config['window_samples'], self.config['step_samples'], row["split"]
                for s in range(0, pre.shape[1] - win + 1, step):
                    p = pos[split]
                    memmaps[f'data_{split}'][p] = pre[:, s:s+win]
                    memmaps[f'labels_{split}'][p] = label_map[row["base_label"]]
                    memmaps[f'subjects_{split}'][p] = row['subject_id']
                    memmaps[f'trials_{split}'][p] = row['rep']
                    pos[split] += 1
            except Exception as e:
                logger.warning(f"Failed to process row {idx} ({matpath.name}): {e}")

    def _normalize_data(self, memmaps: Dict) -> SubjectZScoreNormalizer:
        logger.info("Step 4: Normalizing data...")
        normalizer = SubjectZScoreNormalizer(per_channel=self.config['z_score_per_channel'])
        if 'data_train' in memmaps:
            normalizer.fit(memmaps['data_train'], memmaps['subjects_train'])
            logger.info("Overwriting training data with normalized values...")
            memmaps['data_train'][:] = normalizer.transform(memmaps['data_train'], memmaps['subjects_train'])
            if 'data_test' in memmaps:
                logger.info("Overwriting test data with normalized values...")
                memmaps['data_test'][:] = normalizer.transform(memmaps['data_test'], memmaps['subjects_test'])
        return normalizer

    def _save_npz_files(self, memmaps: Dict):
        logger.info("Step 5: Saving final NPZ files...")
        for split in ["train", "test"]:
            if f'data_{split}' in memmaps:
                np.savez_compressed(getattr(self, f'{split}_out_path'), data=memmaps[f'data_{split}'], labels=memmaps[f'labels_{split}'], subject_ids=memmaps[f'subjects_{split}'], trial_ids=memmaps[f'trials_{split}'])
                logger.info(f"Saved {split} data to {getattr(self, f'{split}_out_path')}")

    def _save_stats_and_config(self, normalizer: SubjectZScoreNormalizer, df: pd.DataFrame, memmaps: Dict):
        logger.info("Step 6: Saving stats and config files...")
        params_for_stats = {k: v for k, v in self.config.items() if isinstance(v, (str, int, float, bool, list))}
        train_trials = sorted(np.unique(memmaps['trials_train'][:]).tolist()) if 'trials_train' in memmaps else []
        test_trials = sorted(np.unique(memmaps['trials_test'][:]).tolist()) if 'trials_test' in memmaps else []
        metadata = {'n_classes': len(df['base_label'].unique()), 'n_subjects': len(df['subject_id'].unique()), 'train_trial_ids': train_trials, 'test_trial_ids': test_trials}
        
        stats_to_save = {'config': params_for_stats, 'normalization_stats': normalizer.get_stats(), 'metadata': metadata}
        np.savez_compressed(self.stats_out_path, **stats_to_save)
        
        json_config = self.config.copy()
        json_config.update(metadata)
        serializable_config = {k: v for k, v in json_config.items() if isinstance(v, (str, int, float, bool, list, dict))}
        with open(self.config_json_path, 'w') as f:
            json.dump(serializable_config, f, indent=4)
        logger.info(f"Saved stats and config to {self.out_dir}")

    def _cleanup(self):
        logger.info("Step 7: Cleaning up temporary memmap files...")
        for path in self.out_dir.glob("*.mmap"):
            if path.exists():
                try: path.unlink(); logger.info(f"  Removed {path.name}")
                except OSError as e: logger.warning(f"  Could not remove {path.name}: {e}")