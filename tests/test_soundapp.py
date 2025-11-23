"""Test cases for soundapp package."""

import pytest
import numpy as np
from pathlib import Path
from scipy.io import wavfile
from soundapp import __version__, process_wav_file, Instrument


def test_version():
    """Test that version is defined."""
    assert __version__ is not None
    assert isinstance(__version__, str)


def test_example():
    """Example test case - replace with actual tests."""
    assert True


class TestExample:
    """Example test class - replace with actual test classes."""

    def test_example_method(self):
        """Example test method."""
        assert 1 + 1 == 2


class TestProcessWavFile:
    """Test cases for process_wav_file function."""

    @pytest.fixture
    def temp_wav_file(self, tmp_path):
        """Create a temporary WAV file for testing."""
        # Create 3 seconds of audio at 44100 Hz
        sample_rate = 44100
        duration = 3  # seconds
        frequency = 440  # A4 note

        # Generate a sine wave
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio_data = np.sin(2 * np.pi * frequency * t)

        # Convert to 16-bit PCM
        audio_data = (audio_data * 32767).astype(np.int16)

        # Save to WAV file
        wav_path = tmp_path / "test_audio.wav"
        wavfile.write(wav_path, sample_rate, audio_data)

        return wav_path

    @pytest.fixture
    def temp_stereo_wav_file(self, tmp_path):
        """Create a temporary stereo WAV file for testing."""
        sample_rate = 44100
        duration = 2  # seconds
        frequency = 440

        # Generate stereo audio
        t = np.linspace(0, duration, int(sample_rate * duration))
        left_channel = np.sin(2 * np.pi * frequency * t)
        right_channel = np.sin(2 * np.pi * (frequency * 1.5) * t)

        # Stack channels
        stereo_data = np.column_stack((left_channel, right_channel))
        stereo_data = (stereo_data * 32767).astype(np.int16)

        # Save to WAV file
        wav_path = tmp_path / "test_stereo.wav"
        wavfile.write(wav_path, sample_rate, stereo_data)

        return wav_path

    def test_process_wav_file_basic(self, temp_wav_file):
        """Test basic WAV file processing."""
        features = process_wav_file(temp_wav_file)

        # Should have 3 feature vectors (3 seconds of audio)
        assert len(features) == 3

        # Each feature vector should have 33 elements by default
        assert all(len(f) == 33 for f in features)

        # All features should be numpy arrays
        assert all(isinstance(f, np.ndarray) for f in features)

        # Features should be non-negative (magnitudes)
        assert all(np.all(f >= 0) for f in features)

    def test_process_wav_file_custom_features(self, temp_wav_file):
        """Test WAV file processing with custom number of features."""
        num_features = 50
        features = process_wav_file(temp_wav_file, num_features=num_features)

        # Each feature vector should have the specified number of features
        assert all(len(f) == num_features for f in features)

    def test_process_wav_file_stereo(self, temp_stereo_wav_file):
        """Test processing of stereo WAV files."""
        features = process_wav_file(temp_stereo_wav_file)

        # Should have 2 feature vectors (2 seconds of audio)
        assert len(features) == 2

        # Each feature vector should have 33 elements
        assert all(len(f) == 33 for f in features)

    def test_process_wav_file_nonexistent(self):
        """Test error handling for non-existent file."""
        with pytest.raises(FileNotFoundError):
            process_wav_file("nonexistent_file.wav")

    def test_process_wav_file_path_types(self, temp_wav_file):
        """Test that function accepts both str and Path objects."""
        # Test with Path object
        features_path = process_wav_file(temp_wav_file)

        # Test with string
        features_str = process_wav_file(str(temp_wav_file))

        # Both should produce the same number of features
        assert len(features_path) == len(features_str)

    def test_feature_vector_properties(self, temp_wav_file):
        """Test properties of the extracted feature vectors."""
        features = process_wav_file(temp_wav_file)

        for feature_vector in features:
            # Should be 1D array
            assert feature_vector.ndim == 1

            # Should contain finite values
            assert np.all(np.isfinite(feature_vector))

            # Should not be all zeros (since we have a sine wave)
            assert np.any(feature_vector > 0)


class TestInstrument:
    """Test cases for Instrument class."""

    @pytest.fixture
    def sample_dataset(self):
        """Create a sample dataset for testing."""
        dataset = [
            ([1.0 + i * 0.1] * 33, "guitar")
            for i in range(5)
        ] + [
            ([2.0 + i * 0.1] * 33, "piano")
            for i in range(5)
        ] + [
            ([3.0 + i * 0.1] * 33, "violin")
            for i in range(5)
        ]
        return dataset

    def test_instrument_initialization(self):
        """Test that Instrument can be instantiated."""
        model = Instrument()
        assert model is not None
        assert hasattr(model, "classifier")
        assert not model.is_trained

    def test_learn_basic(self, sample_dataset):
        """Test basic learning functionality."""
        model = Instrument()
        result = model.learn(sample_dataset)

        # Should return the fitted classifier
        assert result is not None
        assert model.is_trained

    def test_learn_validates_feature_length(self):
        """Test that learn validates feature vector length."""
        model = Instrument()

        # Dataset with invalid feature vector length
        invalid_dataset = [
            ([1.0] * 32, "guitar"),  # Wrong length
            ([2.0] * 33, "piano"),
        ]

        with pytest.raises(ValueError, match="has length 32, expected 33"):
            model.learn(invalid_dataset)

    def test_learn_empty_dataset(self):
        """Test that learn rejects empty dataset."""
        model = Instrument()

        with pytest.raises(ValueError, match="Dataset cannot be empty"):
            model.learn([])

    def test_learn_insufficient_samples(self):
        """Test that learn requires at least 2 samples."""
        model = Instrument()

        with pytest.raises(ValueError, match="at least 2 samples"):
            model.learn([([1.0] * 33, "guitar")])

    def test_learn_with_different_instruments(self):
        """Test learning with multiple instrument types."""
        model = Instrument()

        dataset = [
            ([1.0] * 33, "guitar"),
            ([2.0] * 33, "piano"),
            ([3.0] * 33, "violin"),
            ([1.1] * 33, "guitar"),
            ([2.1] * 33, "piano"),
        ]

        model.learn(dataset)
        assert model.is_trained

    def test_predict_before_training(self):
        """Test that predict raises error before training."""
        model = Instrument()

        with pytest.raises(RuntimeError, match="must be trained"):
            model.predict([1.0] * 33)

    def test_predict_invalid_feature_length(self, sample_dataset):
        """Test that predict validates feature vector length."""
        model = Instrument()
        model.learn(sample_dataset)

        with pytest.raises(ValueError, match="has length 32, expected 33"):
            model.predict([1.0] * 32)

    def test_predict_after_training(self, sample_dataset):
        """Test prediction after training."""
        model = Instrument()
        model.learn(sample_dataset)

        # Predict with a feature vector similar to guitar
        prediction = model.predict([1.2] * 33)

        # Should return a string (instrument name)
        assert isinstance(prediction, str)
        # Should be one of the trained classes
        assert prediction in ["guitar", "piano", "violin"]

    def test_predict_proba_before_training(self):
        """Test that predict_proba raises error before training."""
        model = Instrument()

        with pytest.raises(RuntimeError, match="must be trained"):
            model.predict_proba([1.0] * 33)

    def test_predict_proba_invalid_feature_length(self, sample_dataset):
        """Test that predict_proba validates feature vector length."""
        model = Instrument()
        model.learn(sample_dataset)

        with pytest.raises(ValueError, match="has length 32, expected 33"):
            model.predict_proba([1.0] * 32)

    def test_predict_proba_after_training(self, sample_dataset):
        """Test probability prediction after training."""
        model = Instrument()
        model.learn(sample_dataset)

        # Predict probabilities
        probabilities = model.predict_proba([1.2] * 33)

        # Should be a numpy array
        assert isinstance(probabilities, np.ndarray)

        # Should have probabilities for all classes (3 instruments)
        assert len(probabilities) == 3

        # Probabilities should sum to approximately 1
        assert np.isclose(np.sum(probabilities), 1.0)

        # All probabilities should be between 0 and 1
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)

    def test_learn_with_numpy_arrays(self):
        """Test that learn works with feature vectors as lists."""
        model = Instrument()

        # Dataset with numpy arrays converted to lists
        dataset = [
            (np.random.rand(33).tolist(), "guitar"),
            (np.random.rand(33).tolist(), "piano"),
            (np.random.rand(33).tolist(), "guitar"),
        ]

        result = model.learn(dataset)
        assert model.is_trained
        assert result is not None

    def test_prediction_consistency(self, sample_dataset):
        """Test that predictions are consistent for the same input."""
        model = Instrument()
        model.learn(sample_dataset)

        test_vector = [1.5] * 33

        # Make multiple predictions
        pred1 = model.predict(test_vector)
        pred2 = model.predict(test_vector)

        # Should be consistent
        assert pred1 == pred2
