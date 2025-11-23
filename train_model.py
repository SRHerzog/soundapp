#!/usr/bin/env python3
"""
Train and evaluate the Instrument classifier using data from the data directory.

This script:
1. Loads WAV files from the data directory
2. Extracts feature vectors using FFT
3. Performs train/test split
4. Trains the Instrument classifier
5. Evaluates and reports performance metrics
"""

import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from scipy.io import wavfile

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from soundapp import process_wav_file, Instrument


def create_sample_instruments(data_dir: Path):
    """
    Create sample WAV files for guitar and piano to complement the trumpet data.

    Args:
        data_dir: Directory to save sample files
    """
    print("Creating sample instrument files for demonstration...")

    sample_rate = 44100
    duration = 3

    # Guitar - lower frequency emphasis
    t = np.linspace(0, duration, int(sample_rate * duration))
    guitar = (
        np.sin(2 * np.pi * 196 * t) +  # G3
        0.7 * np.sin(2 * np.pi * 247 * t) +  # B3
        0.5 * np.sin(2 * np.pi * 294 * t)  # D4
    )
    guitar = guitar / np.max(np.abs(guitar))
    guitar = (guitar * 32767).astype(np.int16)

    # Piano - broader frequency range
    piano = (
        np.sin(2 * np.pi * 262 * t) +  # C4
        0.8 * np.sin(2 * np.pi * 330 * t) +  # E4
        0.6 * np.sin(2 * np.pi * 392 * t) +  # G4
        0.4 * np.sin(2 * np.pi * 523 * t)  # C5
    )
    piano = piano / np.max(np.abs(piano))
    piano = (piano * 32767).astype(np.int16)

    # Save files
    guitar_file = data_dir / "sample_guitar.wav"
    piano_file = data_dir / "sample_piano.wav"

    wavfile.write(guitar_file, sample_rate, guitar)
    wavfile.write(piano_file, sample_rate, piano)

    print(f"  ✓ Created {guitar_file}")
    print(f"  ✓ Created {piano_file}")
    print()

    return [guitar_file, piano_file]


def load_data_from_directory(data_dir: Path):
    """
    Load all WAV files from the data directory and extract features.

    Args:
        data_dir: Path to data directory

    Returns:
        List of (feature_vector, label) tuples
    """
    dataset = []

    # Find all WAV files (excluding Zone.Identifier files)
    wav_files = [f for f in data_dir.glob("*.wav")
                 if not f.name.endswith(".wav:Zone.Identifier")]

    if not wav_files:
        print("⚠️  No WAV files found in data directory!")
        return dataset

    print(f"Found {len(wav_files)} WAV files")
    print()

    for wav_file in wav_files:
        # Extract instrument name from filename
        # Trumpet files have "Trumpet" in name, sample files have instrument in name
        filename = wav_file.stem.lower()

        if "trumpet" in filename:
            instrument = "trumpet"
        elif "guitar" in filename:
            instrument = "guitar"
        elif "piano" in filename:
            instrument = "piano"
        else:
            # Default to using first word before underscore or just filename
            instrument = filename.split('_')[0]

        print(f"Processing: {wav_file.name}")
        print(f"  Instrument: {instrument}")

        try:
            # Extract features
            features = process_wav_file(wav_file)
            print(f"  Extracted {len(features)} feature vectors (1-second chunks)")

            # Add each feature vector to dataset
            for fv in features:
                dataset.append((fv.tolist(), instrument))

        except Exception as e:
            print(f"  ❌ Error processing {wav_file.name}: {e}")
            continue

        print()

    return dataset


def main():
    """Main training and evaluation pipeline."""
    print("=" * 70)
    print("SoundApp - Instrument Classifier Training & Evaluation")
    print("=" * 70)
    print()

    # Setup paths
    data_dir = Path("data")

    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        print("   Creating data directory...")
        data_dir.mkdir(exist_ok=True)

    # Create sample instruments if we only have trumpet
    wav_files = list(data_dir.glob("*.wav"))
    has_multiple_instruments = any(
        "guitar" in f.stem.lower() or "piano" in f.stem.lower()
        for f in wav_files
    )

    if not has_multiple_instruments:
        print("ℹ️  Only trumpet files found. Creating sample guitar and piano files...")
        print()
        create_sample_instruments(data_dir)

    # Load data
    print("Loading and processing WAV files...")
    print("-" * 70)
    dataset = load_data_from_directory(data_dir)

    if len(dataset) < 2:
        print("❌ Insufficient data for training. Need at least 2 samples.")
        return

    # Display dataset statistics
    print("=" * 70)
    print("Dataset Statistics")
    print("=" * 70)
    print(f"Total samples: {len(dataset)}")

    # Count samples per instrument
    from collections import Counter
    instrument_counts = Counter(label for _, label in dataset)
    print(f"Instruments: {len(instrument_counts)}")
    for instrument, count in sorted(instrument_counts.items()):
        print(f"  - {instrument}: {count} samples")
    print()

    # Prepare data for sklearn
    X = np.array([fv for fv, _ in dataset])
    y = np.array([label for _, label in dataset])

    print(f"Feature matrix shape: {X.shape}")
    print(f"Label vector shape: {y.shape}")
    print()

    # Train/test split
    print("=" * 70)
    print("Train/Test Split")
    print("=" * 70)

    test_size = 0.3  # 30% for testing
    random_state = 42

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Test size: {test_size * 100:.0f}%")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print()

    # Convert back to list format for Instrument class
    train_dataset = [(X_train[i].tolist(), y_train[i]) for i in range(len(X_train))]

    # Train model
    print("=" * 70)
    print("Training Model")
    print("=" * 70)

    model = Instrument()
    print(f"Model: {model.classifier}")
    print()

    print("Training...")
    model.learn(train_dataset)
    print("✓ Training complete!")
    print()

    # Make predictions on test set
    print("=" * 70)
    print("Evaluation Results")
    print("=" * 70)

    y_pred = []
    y_pred_proba = []

    for i in range(len(X_test)):
        pred = model.predict(X_test[i].tolist())
        proba = model.predict_proba(X_test[i].tolist())
        y_pred.append(pred)
        y_pred_proba.append(proba)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print()

    # Classification report
    print("Classification Report:")
    print("-" * 70)
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix
    print("Confusion Matrix:")
    print("-" * 70)
    cm = confusion_matrix(y_test, y_pred, labels=sorted(set(y)))

    # Print confusion matrix with labels
    instruments = sorted(set(y))
    print(f"{'':12}", end="")
    for inst in instruments:
        print(f"{inst:12}", end="")
    print()
    print("-" * (12 + 12 * len(instruments)))

    for i, inst in enumerate(instruments):
        print(f"{inst:12}", end="")
        for j in range(len(instruments)):
            print(f"{cm[i][j]:12}", end="")
        print()
    print()

    # Show sample predictions with probabilities
    print("=" * 70)
    print("Sample Predictions (first 5 test samples)")
    print("=" * 70)

    for i in range(min(5, len(y_test))):
        print(f"Sample {i + 1}:")
        print(f"  True label:      {y_test[i]}")
        print(f"  Predicted label: {y_pred[i]}")
        print(f"  Correct: {'✓' if y_test[i] == y_pred[i] else '✗'}")
        print(f"  Probabilities:")
        for inst, prob in zip(instruments, y_pred_proba[i]):
            print(f"    {inst:12} {prob:.4f}")
        print()

    # Summary
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"✓ Processed {len(wav_files)} WAV files")
    print(f"✓ Extracted {len(dataset)} feature vectors")
    print(f"✓ Trained on {len(X_train)} samples")
    print(f"✓ Tested on {len(X_test)} samples")
    print(f"✓ Final accuracy: {accuracy * 100:.2f}%")
    print()

    print("Training complete! 🎉")


if __name__ == "__main__":
    main()
