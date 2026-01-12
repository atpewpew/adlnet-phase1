"""
EMAHA-DB1 Dataset Reorganization Script

This script reorganizes the EMAHA-DB1 dataset from the original train/test split
into a structured format: sub_<id>/activity_<label>/trial_<id>.csv

Original structure:
- Train/Test split with 25 subject files each
- Each file contains all 21 activities × multiple repetitions sequentially

New structure:
- D:\ADLNET\data\processed\EMAHA-DB1\sub_<id>\activity_<label>\trial_<id>.csv
- 25 subjects × 21 activities × 10 trials = 5,250 files
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Expected duration for each activity (in seconds) at 2000 Hz
ACTIVITY_DURATIONS = {
    1: 8, 2: 8, 3: 8, 4: 8, 5: 8, 6: 8, 7: 8,
    8: 8, 9: 8, 10: 8, 11: 11, 12: 11, 13: 11,
    14: 15, 15: 20, 16: 13, 17: 15, 18: 13, 19: 13,
    20: 13, 21: 13
}

SAMPLING_RATE = 2000  # Hz

# Expected samples for each activity
EXPECTED_SAMPLES = {k: v * SAMPLING_RATE for k, v in ACTIVITY_DURATIONS.items()}

# Paths
DATA_ROOT = Path(__file__).parents[2] / "data"
RAW_DIR = DATA_ROOT / "raw" / "EMAHA-DB1"
TRAIN_DIR = RAW_DIR / "TrainCSV_C23" / "TrainCSV_C23"
TEST_DIR = RAW_DIR / "TestCSV_C23" / "TestCSV_C23"
OUTPUT_DIR = DATA_ROOT / "processed" / "EMAHA-DB1"

# Columns to keep in reorganized files
COLUMNS_TO_KEEP = ['Chan_1', 'Chan_2', 'Chan_3', 'Chan_4', 'Chan_5', 'Marker', 'MSegment']

# Columns to remove (redundant in new structure)
COLUMNS_TO_REMOVE = ['Label', 'Repition', 'Trial']


def validate_duration(df, activity_label, expected_samples):
    """Validate that the activity segment has the expected number of samples."""
    actual_samples = len(df)
    tolerance = int(0.05 * expected_samples)  # 5% tolerance
    
    if abs(actual_samples - expected_samples) > tolerance:
        return False, actual_samples
    return True, actual_samples


def process_subject_file(file_path, subject_id):
    """
    Process a single subject CSV file and extract all (activity, repetition) segments.
    
    Returns:
        dict: {(activity_label, repetition_id): DataFrame}
    """
    print(f"  Processing: {file_path.name}")
    
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"    ERROR: Failed to read {file_path.name}: {e}")
        return {}
    
    # Check required columns
    required_cols = ['Label', 'Repition'] + COLUMNS_TO_KEEP
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"    ERROR: Missing columns: {missing_cols}")
        return {}
    
    segments = {}
    stats = defaultdict(int)
    
    # Group by Label and Repition
    grouped = df.groupby(['Label', 'Repition'], sort=False)
    
    for (label, repetition), group_df in grouped:
        label = int(label)
        repetition = int(repetition)
        
        # Validate duration
        expected = EXPECTED_SAMPLES.get(label, None)
        if expected:
            is_valid, actual = validate_duration(group_df, label, expected)
            if not is_valid:
                print(f"    WARNING: Activity {label}, Rep {repetition}: "
                      f"Expected ~{expected} samples, got {actual} samples")
                stats['duration_mismatch'] += 1
        
        # Extract only the columns we want to keep
        segment_df = group_df[COLUMNS_TO_KEEP].copy()
        
        # Reset index for clean CSV output
        segment_df.reset_index(drop=True, inplace=True)
        
        segments[(label, repetition)] = segment_df
        stats['segments_extracted'] += 1
    
    print(f"    Extracted {stats['segments_extracted']} segments "
          f"({stats['duration_mismatch']} duration warnings)")
    
    return segments


def reorganize_dataset():
    """Main function to reorganize the entire EMAHA-DB1 dataset."""
    
    print("=" * 80)
    print("EMAHA-DB1 DATASET REORGANIZATION")
    print("=" * 80)
    print(f"\nInput directories:")
    print(f"  Train: {TRAIN_DIR}")
    print(f"  Test:  {TEST_DIR}")
    print(f"\nOutput directory:")
    print(f"  {OUTPUT_DIR}")
    print(f"\nExpected output structure:")
    print(f"  25 subjects × 21 activities × 10 trials = 5,250 CSV files")
    print("=" * 80)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Statistics tracking
    global_stats = {
        'subjects_processed': 0,
        'subjects_failed': 0,
        'files_created': 0,
        'files_failed': 0,
        'total_segments': 0,
        'missing_segments': []
    }
    
    # Process all 25 subjects
    for subject_num in range(1, 26):
        subject_id = f"S{subject_num:03d}"
        
        print(f"\n{'='*80}")
        print(f"Processing Subject {subject_num}/25: {subject_id}")
        print(f"{'='*80}")
        
        # File paths for this subject
        train_file = TRAIN_DIR / f"{subject_id}_tr.csv"
        test_file = TEST_DIR / f"{subject_id}_tt.csv"
        
        # Check if files exist
        if not train_file.exists():
            print(f"  ERROR: Training file not found: {train_file}")
            global_stats['subjects_failed'] += 1
            continue
        
        if not test_file.exists():
            print(f"  ERROR: Test file not found: {test_file}")
            global_stats['subjects_failed'] += 1
            continue
        
        # Process both train and test files
        train_segments = process_subject_file(train_file, subject_id)
        test_segments = process_subject_file(test_file, subject_id)
        
        # Combine segments from both files
        all_segments = {**train_segments, **test_segments}
        
        if not all_segments:
            print(f"  ERROR: No segments extracted for {subject_id}")
            global_stats['subjects_failed'] += 1
            continue
        
        print(f"\n  Total segments for {subject_id}: {len(all_segments)}")
        
        # Create directory structure and save files
        subject_dir = OUTPUT_DIR / f"sub_{subject_num}"
        subject_dir.mkdir(exist_ok=True)
        
        files_created_for_subject = 0
        
        for (label, repetition), segment_df in all_segments.items():
            # Create activity directory
            activity_dir = subject_dir / f"activity_{label}"
            activity_dir.mkdir(exist_ok=True)
            
            # Save file
            output_file = activity_dir / f"trial_{repetition}.csv"
            
            try:
                segment_df.to_csv(output_file, index=False)
                files_created_for_subject += 1
                global_stats['files_created'] += 1
            except Exception as e:
                print(f"  ERROR: Failed to save {output_file}: {e}")
                global_stats['files_failed'] += 1
        
        print(f"  ✓ Created {files_created_for_subject} files for {subject_id}")
        global_stats['subjects_processed'] += 1
        global_stats['total_segments'] += len(all_segments)
        
        # Check for missing trials (optional validation)
        expected_trials = set()
        for activity in range(1, 22):
            for trial in range(1, 11):
                expected_trials.add((activity, trial))
        
        actual_trials = set(all_segments.keys())
        missing = expected_trials - actual_trials
        
        if missing:
            print(f"  WARNING: Missing {len(missing)} expected segments for {subject_id}")
            for act, rep in sorted(missing)[:5]:  # Show first 5
                print(f"    - Activity {act}, Trial {rep}")
                global_stats['missing_segments'].append((subject_num, act, rep))
    
    # Print final summary
    print("\n" + "=" * 80)
    print("REORGANIZATION COMPLETE")
    print("=" * 80)
    print(f"\nSummary:")
    print(f"  Subjects processed:    {global_stats['subjects_processed']}/25")
    print(f"  Subjects failed:       {global_stats['subjects_failed']}")
    print(f"  Files created:         {global_stats['files_created']}")
    print(f"  Files failed:          {global_stats['files_failed']}")
    print(f"  Total segments:        {global_stats['total_segments']}")
    print(f"  Missing segments:      {len(global_stats['missing_segments'])}")
    
    if global_stats['missing_segments']:
        print(f"\n  First 10 missing segments:")
        for sub, act, rep in global_stats['missing_segments'][:10]:
            print(f"    - Subject {sub}, Activity {act}, Trial {rep}")
    
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("=" * 80)
    
    # Save reorganization report
    report_file = OUTPUT_DIR / "reorganization_report.txt"
    with open(report_file, 'w') as f:
        f.write("EMAHA-DB1 Dataset Reorganization Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Subjects processed: {global_stats['subjects_processed']}/25\n")
        f.write(f"Files created: {global_stats['files_created']}\n")
        f.write(f"Files failed: {global_stats['files_failed']}\n")
        f.write(f"Missing segments: {len(global_stats['missing_segments'])}\n\n")
        
        if global_stats['missing_segments']:
            f.write("Missing segments:\n")
            for sub, act, rep in global_stats['missing_segments']:
                f.write(f"  Subject {sub}, Activity {act}, Trial {rep}\n")
    
    print(f"\nReport saved to: {report_file}")


if __name__ == "__main__":
    reorganize_dataset()
