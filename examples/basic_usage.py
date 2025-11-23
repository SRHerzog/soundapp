"""Basic usage examples for soundapp package."""

import numpy as np
from scipy.io import wavfile
from pathlib import Path
from soundapp import __version__, process_wav_file, Instrument
from soundapp.core import example_function, ExampleClass


def main():
    """Demonstrate basic usage of the soundapp package."""
    # Show package version
    print(f"soundapp version: {__version__}")
    print()

    # Example 1: Using the example_function
    print("Example 1: Using example_function")
    result = example_function("Hello, World!")
    print(f"Result: {result}")
    print()

    # Example 2: Using ExampleClass
    print("Example 2: Using ExampleClass")
    obj = ExampleClass("soundapp")
    greeting = obj.greet()
    print(f"Greeting: {greeting}")
    print()

    # Example 3: Processing a WAV file
    print("Example 3: Processing a WAV file")

    # Create a sample WAV file for demonstration
    sample_wav_path = Path("sample_audio.wav")
    create_sample_wav_file(sample_wav_path)

    # Process the WAV file to extract features
    features = process_wav_file(sample_wav_path)

    print(f"Number of 1-second chunks: {len(features)}")
    print(f"Feature vector shape: {features[0].shape}")
    print(f"First feature vector (first 10 values): {features[0][:10]}")
    print()

    # Show statistics about the features
    print("Feature statistics:")
    all_features = np.array(features)
    print(f"  Mean feature magnitude: {np.mean(all_features):.2f}")
    print(f"  Max feature magnitude: {np.max(all_features):.2f}")
    print(f"  Min feature magnitude: {np.min(all_features):.2f}")
    print()

    # Clean up the sample file
    sample_wav_path.unlink()
    print("Sample WAV file cleaned up")
    print()

    # Example 4: Training an Instrument classifier
    print("Example 4: Training an Instrument classifier")

    # Create a sample dataset with different "instruments"
    # In a real scenario, these would be feature vectors extracted from actual audio
    training_dataset = []

    # Simulate guitar features (lower frequency emphasis)
    for i in range(10):
        fv = [1000 + np.random.rand() * 500] + [100 + np.random.rand() * 50] * 32
        training_dataset.append((fv, "guitar"))

    # Simulate piano features (broader frequency range)
    for i in range(10):
        fv = [2000 + np.random.rand() * 500] + [200 + np.random.rand() * 100] * 32
        training_dataset.append((fv, "piano"))

    # Simulate violin features (higher frequency emphasis)
    for i in range(10):
        fv = [1500 + np.random.rand() * 500] + [300 + np.random.rand() * 150] * 32
        training_dataset.append((fv, "violin"))

    # Create and train the model
    model = Instrument()
    print(f"Training model with {len(training_dataset)} samples...")
    model.learn(training_dataset)
    print("✓ Model trained successfully!")
    print()

    # Make predictions
    print("Making predictions:")

    # Test with a guitar-like feature vector
    guitar_test = [1100.0] + [120.0] * 32
    prediction = model.predict(guitar_test)
    probabilities = model.predict_proba(guitar_test)
    print(f"  Guitar-like features → Predicted: {prediction}")
    print(f"    Probabilities: {dict(zip(['guitar', 'piano', 'violin'], probabilities))}")

    # Test with a piano-like feature vector
    piano_test = [2100.0] + [220.0] * 32
    prediction = model.predict(piano_test)
    probabilities = model.predict_proba(piano_test)
    print(f"  Piano-like features → Predicted: {prediction}")
    print(f"    Probabilities: {dict(zip(['guitar', 'piano', 'violin'], probabilities))}")

    # Test with a violin-like feature vector
    violin_test = [1600.0] + [320.0] * 32
    prediction = model.predict(violin_test)
    probabilities = model.predict_proba(violin_test)
    print(f"  Violin-like features → Predicted: {prediction}")
    print(f"    Probabilities: {dict(zip(['guitar', 'piano', 'violin'], probabilities))}")
    print()


def create_sample_wav_file(filepath: Path) -> None:
    """
    Create a sample WAV file for demonstration purposes.

    Creates a 2-second audio file with a combination of sine waves
    at different frequencies.

    Args:
        filepath: Path where the WAV file should be saved
    """
    sample_rate = 44100  # 44.1 kHz
    duration = 2  # seconds

    # Create time array
    t = np.linspace(0, duration, int(sample_rate * duration))

    # Create a combination of frequencies (musical chord)
    frequency_1 = 440.0  # A4
    frequency_2 = 554.37  # C#5
    frequency_3 = 659.25  # E5

    # Generate sine waves and combine them
    audio_data = (
        np.sin(2 * np.pi * frequency_1 * t) +
        0.7 * np.sin(2 * np.pi * frequency_2 * t) +
        0.5 * np.sin(2 * np.pi * frequency_3 * t)
    )

    # Normalize to avoid clipping
    audio_data = audio_data / np.max(np.abs(audio_data))

    # Convert to 16-bit PCM
    audio_data = (audio_data * 32767).astype(np.int16)

    # Write to WAV file
    wavfile.write(filepath, sample_rate, audio_data)
    print(f"Created sample WAV file: {filepath}")


if __name__ == "__main__":
    main()
