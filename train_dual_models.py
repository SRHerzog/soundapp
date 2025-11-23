#!/usr/bin/env python3
"""
Train two separate binary classifiers and test all data against both.

Model 1: Trumpet Detector (trumpet vs non-trumpet)
Model 2: Saxophone Detector (Alto + Tenor vs non-saxophone)

All data files are tested against both models to compare predictions.
"""

import sys
from pathlib import Path
import numpy as np
from collections import defaultdict

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from soundapp import process_wav_file, Instrument


def classify_file(filename: str) -> str:
    """
    Determine the instrument type from filename.

    Args:
        filename: Name of the WAV file

    Returns:
        Instrument category: 'trumpet', 'alto', 'tenor', 'guitar', 'piano', or 'other'
    """
    filename_lower = filename.lower()

    if "trumpet" in filename_lower:
        return "trumpet"
    elif "alto" in filename_lower:
        return "alto"
    elif "tenor" in filename_lower:
        return "tenor"
    elif "guitar" in filename_lower:
        return "guitar"
    elif "piano" in filename_lower:
        return "piano"
    else:
        return "other"


def load_all_data(data_dir: Path):
    """
    Load all WAV files and extract features with detailed labeling.

    Args:
        data_dir: Path to data directory

    Returns:
        Dictionary with file info and features
    """
    all_files = []

    # Find all WAV files
    wav_files = sorted([f for f in data_dir.glob("*.wav")
                       if not f.name.endswith("Zone.Identifier")])

    print(f"Found {len(wav_files)} WAV files:")
    print("=" * 70)

    for wav_file in wav_files:
        instrument_type = classify_file(wav_file.name)

        print(f"\n{wav_file.name}")
        print(f"  Instrument type: {instrument_type}")

        try:
            # Extract features
            features = process_wav_file(wav_file)
            print(f"  Extracted {len(features)} feature vectors")

            # Store each feature vector with metadata
            for idx, fv in enumerate(features):
                all_files.append({
                    'filename': wav_file.name,
                    'instrument': instrument_type,
                    'chunk_idx': idx,
                    'features': fv.tolist()
                })

        except Exception as e:
            print(f"  ❌ Error: {e}")
            continue

    print("\n" + "=" * 70)
    return all_files


def create_binary_datasets(all_data, positive_class, positive_instruments):
    """
    Create binary classification dataset.

    Args:
        all_data: List of all data samples
        positive_class: Name of positive class (e.g., "trumpet")
        positive_instruments: List of instrument types to consider positive

    Returns:
        List of (features, label) tuples
    """
    dataset = []

    for sample in all_data:
        features = sample['features']

        # Determine if this is positive or negative class
        if sample['instrument'] in positive_instruments:
            label = positive_class
        else:
            label = f"not_{positive_class}"

        dataset.append((features, label))

    return dataset


def main():
    """Main training and evaluation pipeline."""
    print("=" * 70)
    print("Dual Binary Classifier Training & Evaluation")
    print("=" * 70)
    print()
    print("Model 1: Trumpet Detector (trumpet vs non-trumpet)")
    print("Model 2: Saxophone Detector (alto + tenor vs non-saxophone)")
    print()

    # Setup
    data_dir = Path("data")

    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        return

    # Load all data
    print("=" * 70)
    print("Loading Data")
    print("=" * 70)
    all_data = load_all_data(data_dir)

    if not all_data:
        print("❌ No data loaded!")
        return

    # Summary statistics
    print("\nDataset Summary:")
    print("-" * 70)
    instrument_counts = defaultdict(int)
    file_counts = defaultdict(int)

    for sample in all_data:
        instrument_counts[sample['instrument']] += 1
        file_counts[sample['filename']] += 1

    print(f"Total feature vectors: {len(all_data)}")
    print(f"Total files: {len(file_counts)}")
    print("\nSamples per instrument type:")
    for inst, count in sorted(instrument_counts.items()):
        print(f"  {inst:12} {count:3} samples")
    print()

    # Create binary datasets
    print("=" * 70)
    print("Creating Binary Datasets")
    print("=" * 70)

    # Trumpet dataset: trumpet vs not_trumpet
    trumpet_dataset = create_binary_datasets(
        all_data,
        positive_class="trumpet",
        positive_instruments=["trumpet"]
    )

    trumpet_pos = sum(1 for _, label in trumpet_dataset if label == "trumpet")
    trumpet_neg = sum(1 for _, label in trumpet_dataset if label == "not_trumpet")

    print(f"\nTrumpet Dataset:")
    print(f"  trumpet:     {trumpet_pos} samples")
    print(f"  not_trumpet: {trumpet_neg} samples")

    # Saxophone dataset: saxophone vs not_saxophone
    saxophone_dataset = create_binary_datasets(
        all_data,
        positive_class="saxophone",
        positive_instruments=["alto", "tenor"]
    )

    sax_pos = sum(1 for _, label in saxophone_dataset if label == "saxophone")
    sax_neg = sum(1 for _, label in saxophone_dataset if label == "not_saxophone")

    print(f"\nSaxophone Dataset:")
    print(f"  saxophone:     {sax_pos} samples")
    print(f"  not_saxophone: {sax_neg} samples")
    print()

    # Train Model 1: Trumpet Detector
    print("=" * 70)
    print("Training Model 1: Trumpet Detector")
    print("=" * 70)

    trumpet_model = Instrument()
    print("Training...")
    trumpet_model.learn(trumpet_dataset)
    print("✓ Trumpet model trained!")
    print()

    # Train Model 2: Saxophone Detector
    print("=" * 70)
    print("Training Model 2: Saxophone Detector")
    print("=" * 70)

    saxophone_model = Instrument()
    print("Training...")
    saxophone_model.learn(saxophone_dataset)
    print("✓ Saxophone model trained!")
    print()

    # Test all data against both models
    print("=" * 70)
    print("Testing All Data Against Both Models")
    print("=" * 70)
    print()

    # Group results by file
    file_results = defaultdict(lambda: {
        'instrument': None,
        'trumpet_predictions': [],
        'saxophone_predictions': [],
        'trumpet_probas': [],
        'saxophone_probas': []
    })

    for sample in all_data:
        filename = sample['filename']
        features = sample['features']

        # Get predictions from both models
        trumpet_pred = trumpet_model.predict(features)
        trumpet_proba = trumpet_model.predict_proba(features)

        saxophone_pred = saxophone_model.predict(features)
        saxophone_proba = saxophone_model.predict_proba(features)

        # Store results
        file_results[filename]['instrument'] = sample['instrument']
        file_results[filename]['trumpet_predictions'].append(trumpet_pred)
        file_results[filename]['saxophone_predictions'].append(saxophone_pred)
        file_results[filename]['trumpet_probas'].append(trumpet_proba)
        file_results[filename]['saxophone_probas'].append(saxophone_proba)

    # Display results
    print("Predictions by File:")
    print("=" * 70)

    for filename in sorted(file_results.keys()):
        results = file_results[filename]
        instrument = results['instrument']

        # Calculate majority vote and average probabilities
        trumpet_preds = results['trumpet_predictions']
        saxophone_preds = results['saxophone_predictions']

        trumpet_votes = {
            'trumpet': trumpet_preds.count('trumpet'),
            'not_trumpet': trumpet_preds.count('not_trumpet')
        }

        saxophone_votes = {
            'saxophone': saxophone_preds.count('saxophone'),
            'not_saxophone': saxophone_preds.count('not_saxophone')
        }

        # Average probabilities
        trumpet_probas = np.array(results['trumpet_probas'])
        saxophone_probas = np.array(results['saxophone_probas'])

        avg_trumpet_proba = np.mean(trumpet_probas, axis=0)
        avg_saxophone_proba = np.mean(saxophone_probas, axis=0)

        # Determine majority predictions
        trumpet_majority = max(trumpet_votes, key=trumpet_votes.get)
        saxophone_majority = max(saxophone_votes, key=saxophone_votes.get)

        print(f"\n{filename}")
        print(f"  True type: {instrument}")
        print(f"  Chunks: {len(trumpet_preds)}")
        print()
        print(f"  Trumpet Model:")
        print(f"    Prediction: {trumpet_majority}")
        print(f"    Votes: {trumpet_votes['trumpet']} trumpet, {trumpet_votes['not_trumpet']} not_trumpet")
        print(f"    Avg Probability: trumpet={avg_trumpet_proba[0]:.3f}, not_trumpet={avg_trumpet_proba[1]:.3f}")

        # Check if correct
        is_trumpet = instrument == "trumpet"
        trumpet_correct = (trumpet_majority == "trumpet") == is_trumpet
        print(f"    Correct: {'✓' if trumpet_correct else '✗'}")

        print()
        print(f"  Saxophone Model:")
        print(f"    Prediction: {saxophone_majority}")
        print(f"    Votes: {saxophone_votes['saxophone']} saxophone, {saxophone_votes['not_saxophone']} not_saxophone")
        print(f"    Avg Probability: saxophone={avg_saxophone_proba[0]:.3f}, not_saxophone={avg_saxophone_proba[1]:.3f}")

        # Check if correct
        is_saxophone = instrument in ["alto", "tenor"]
        saxophone_correct = (saxophone_majority == "saxophone") == is_saxophone
        print(f"    Correct: {'✓' if saxophone_correct else '✗'}")

    # Overall accuracy
    print("\n" + "=" * 70)
    print("Overall Accuracy")
    print("=" * 70)

    trumpet_correct_count = 0
    saxophone_correct_count = 0
    total_files = len(file_results)

    for filename, results in file_results.items():
        instrument = results['instrument']

        # Majority vote predictions
        trumpet_preds = results['trumpet_predictions']
        saxophone_preds = results['saxophone_predictions']

        trumpet_majority = 'trumpet' if trumpet_preds.count('trumpet') > trumpet_preds.count('not_trumpet') else 'not_trumpet'
        saxophone_majority = 'saxophone' if saxophone_preds.count('saxophone') > saxophone_preds.count('not_saxophone') else 'not_saxophone'

        # Check correctness
        is_trumpet = instrument == "trumpet"
        is_saxophone = instrument in ["alto", "tenor"]

        if (trumpet_majority == "trumpet") == is_trumpet:
            trumpet_correct_count += 1
        if (saxophone_majority == "saxophone") == is_saxophone:
            saxophone_correct_count += 1

    trumpet_accuracy = trumpet_correct_count / total_files * 100
    saxophone_accuracy = saxophone_correct_count / total_files * 100

    print(f"\nTrumpet Model Accuracy: {trumpet_correct_count}/{total_files} = {trumpet_accuracy:.1f}%")
    print(f"Saxophone Model Accuracy: {saxophone_correct_count}/{total_files} = {saxophone_accuracy:.1f}%")

    # Confusion matrices
    print("\n" + "=" * 70)
    print("Confusion Matrices")
    print("=" * 70)

    # Trumpet confusion matrix
    print("\nTrumpet Model:")
    trumpet_tp = sum(1 for f, r in file_results.items()
                     if r['instrument'] == 'trumpet'
                     and r['trumpet_predictions'].count('trumpet') > len(r['trumpet_predictions'])/2)
    trumpet_tn = sum(1 for f, r in file_results.items()
                     if r['instrument'] != 'trumpet'
                     and r['trumpet_predictions'].count('not_trumpet') > len(r['trumpet_predictions'])/2)
    trumpet_fp = sum(1 for f, r in file_results.items()
                     if r['instrument'] != 'trumpet'
                     and r['trumpet_predictions'].count('trumpet') > len(r['trumpet_predictions'])/2)
    trumpet_fn = sum(1 for f, r in file_results.items()
                     if r['instrument'] == 'trumpet'
                     and r['trumpet_predictions'].count('not_trumpet') > len(r['trumpet_predictions'])/2)

    print(f"                Predicted Trumpet    Predicted Not Trumpet")
    print(f"Actually Trumpet       {trumpet_tp:3}                    {trumpet_fn:3}")
    print(f"Not Trumpet            {trumpet_fp:3}                    {trumpet_tn:3}")

    # Saxophone confusion matrix
    print("\nSaxophone Model:")
    sax_tp = sum(1 for f, r in file_results.items()
                 if r['instrument'] in ['alto', 'tenor']
                 and r['saxophone_predictions'].count('saxophone') > len(r['saxophone_predictions'])/2)
    sax_tn = sum(1 for f, r in file_results.items()
                 if r['instrument'] not in ['alto', 'tenor']
                 and r['saxophone_predictions'].count('not_saxophone') > len(r['saxophone_predictions'])/2)
    sax_fp = sum(1 for f, r in file_results.items()
                 if r['instrument'] not in ['alto', 'tenor']
                 and r['saxophone_predictions'].count('saxophone') > len(r['saxophone_predictions'])/2)
    sax_fn = sum(1 for f, r in file_results.items()
                 if r['instrument'] in ['alto', 'tenor']
                 and r['saxophone_predictions'].count('not_saxophone') > len(r['saxophone_predictions'])/2)

    print(f"                 Predicted Sax    Predicted Not Sax")
    print(f"Actually Sax          {sax_tp:3}                {sax_fn:3}")
    print(f"Not Sax               {sax_fp:3}                {sax_tn:3}")

    print("\n" + "=" * 70)
    print("Training Complete! 🎉")
    print("=" * 70)


if __name__ == "__main__":
    main()
