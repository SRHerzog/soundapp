"""Core functionality for soundapp package."""

from typing import Any, List, Union, Tuple
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF


def example_function(value: Any = None) -> str:
    """
    Example function demonstrating the package structure.

    Args:
        value: An example parameter (optional)

    Returns:
        A string result

    Examples:
        >>> example_function("test")
        'Processed: test'
        >>> example_function()
        'Processed: None'
    """
    return f"Processed: {value}"


class ExampleClass:
    """Example class demonstrating the package structure."""

    def __init__(self, name: str) -> None:
        """
        Initialize the ExampleClass.

        Args:
            name: The name for this instance
        """
        self.name = name

    def greet(self) -> str:
        """
        Return a greeting message.

        Returns:
            A greeting string
        """
        return f"Hello from {self.name}!"


def process_wav_file(
    wav_file_path: Union[str, Path], num_features: int = 33
) -> List[np.ndarray]:
    """
    Process a WAV file and extract FFT-based feature vectors from 1-second chunks.

    This function reads a WAV file, divides it into 1-second chunks, performs a
    Fast Fourier Transform (FFT) on each chunk, and extracts a feature vector
    by dividing the frequency spectrum into bins.

    Args:
        wav_file_path: Path to the WAV file to process
        num_features: Number of features to extract per chunk (default: 33)

    Returns:
        A list of numpy arrays, where each array is a feature vector of length
        num_features representing one second of audio

    Raises:
        FileNotFoundError: If the WAV file does not exist
        ValueError: If the WAV file is invalid or cannot be processed

    Examples:
        >>> features = process_wav_file("audio.wav")
        >>> len(features)  # Number of 1-second chunks
        10
        >>> features[0].shape  # Shape of each feature vector
        (33,)
    """
    # Convert to Path object for easier handling
    wav_path = Path(wav_file_path)

    if not wav_path.exists():
        raise FileNotFoundError(f"WAV file not found: {wav_file_path}")

    try:
        # Read the WAV file
        sample_rate, audio_data = wavfile.read(wav_path)
    except Exception as e:
        raise ValueError(f"Error reading WAV file: {e}")

    # Handle stereo audio by converting to mono (average channels)
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    # Convert to float for processing
    audio_data = audio_data.astype(np.float64)

    # Calculate samples per chunk (1 second)
    samples_per_chunk = sample_rate

    # Calculate number of complete chunks
    num_chunks = len(audio_data) // samples_per_chunk

    # List to store feature vectors
    feature_vectors: List[np.ndarray] = []

    # Process each 1-second chunk
    for i in range(num_chunks):
        # Extract chunk
        start_idx = i * samples_per_chunk
        end_idx = start_idx + samples_per_chunk
        chunk = audio_data[start_idx:end_idx]

        # Apply window function to reduce spectral leakage
        window = np.hanning(len(chunk))
        windowed_chunk = chunk * window

        # Perform FFT
        fft_result = np.fft.rfft(windowed_chunk)

        # Get magnitude spectrum (absolute values)
        magnitude_spectrum = np.abs(fft_result)

        # Divide frequency spectrum into num_features bins and extract features
        feature_vector = _extract_frequency_features(
            magnitude_spectrum, num_features
        )

        feature_vectors.append(feature_vector)

    return feature_vectors


def _extract_frequency_features(
    magnitude_spectrum: np.ndarray, num_features: int
) -> np.ndarray:
    """
    Extract frequency features by dividing the magnitude spectrum into bins.

    Args:
        magnitude_spectrum: The magnitude spectrum from FFT
        num_features: Number of features to extract

    Returns:
        A numpy array of length num_features containing mean magnitudes per bin
    """
    spectrum_length = len(magnitude_spectrum)

    # Calculate bin size
    bin_size = spectrum_length / num_features

    features = np.zeros(num_features)

    # Calculate mean magnitude for each frequency bin
    for i in range(num_features):
        start_idx = int(i * bin_size)
        end_idx = int((i + 1) * bin_size)

        # Handle edge case for last bin
        if end_idx > spectrum_length:
            end_idx = spectrum_length

        # Take mean magnitude in this frequency bin
        if start_idx < end_idx:
            features[i] = np.mean(magnitude_spectrum[start_idx:end_idx])

    return features


class Instrument:
    """
    Machine learning model for classifying musical instruments from audio features.

    This class uses a Gaussian Process Classifier to learn patterns from
    feature vectors and classify them into different instrument categories.

    Attributes:
        classifier: The underlying GaussianProcessClassifier model
        is_trained: Boolean indicating whether the model has been trained

    Examples:
        >>> model = Instrument()
        >>> dataset = [
        ...     ([1.0] * 33, "guitar"),
        ...     ([2.0] * 33, "piano"),
        ...     ([1.5] * 33, "guitar"),
        ... ]
        >>> model.learn(dataset)
        >>> # Model is now trained and ready for predictions
    """

    def __init__(self) -> None:
        """
        Initialize the Instrument classifier.

        Creates a GaussianProcessClassifier with RBF kernel.
        """
        # Initialize the Gaussian Process Classifier with RBF kernel
        kernel = RBF(length_scale=1.0)
        self.classifier = GaussianProcessClassifier(
            kernel=kernel, random_state=42, n_restarts_optimizer=10
        )
        self.is_trained = False

    def learn(
        self, dataset: List[Tuple[List[float], str]]
    ) -> GaussianProcessClassifier:
        """
        Train the classifier on a dataset of feature vectors and instrument labels.

        Args:
            dataset: A list of tuples where each tuple contains:
                - fv: A list of 33 float values (feature vector)
                - instrument: A string label for the instrument

        Returns:
            The fitted GaussianProcessClassifier instance

        Raises:
            ValueError: If any feature vector doesn't have exactly 33 elements
            ValueError: If the dataset is empty
            ValueError: If the dataset has fewer than 2 samples

        Examples:
            >>> model = Instrument()
            >>> dataset = [
            ...     ([1.0] * 33, "guitar"),
            ...     ([2.0] * 33, "piano"),
            ... ]
            >>> fitted_clf = model.learn(dataset)
            >>> model.is_trained
            True
        """
        if not dataset:
            raise ValueError("Dataset cannot be empty")

        if len(dataset) < 2:
            raise ValueError(
                "Dataset must contain at least 2 samples for training"
            )

        # Validate feature vector lengths and extract data
        X = []
        y = []

        for i, (fv, instrument) in enumerate(dataset):
            if len(fv) != 33:
                raise ValueError(
                    f"Feature vector at index {i} has length {len(fv)}, "
                    f"expected 33"
                )
            X.append(fv)
            y.append(instrument)

        # Convert to numpy arrays
        X_array = np.array(X)
        y_array = np.array(y)

        # Fit the classifier
        self.classifier.fit(X_array, y_array)
        self.is_trained = True

        return self.classifier

    def predict(self, feature_vector: List[float]) -> str:
        """
        Predict the instrument for a given feature vector.

        Args:
            feature_vector: A list of 33 float values

        Returns:
            The predicted instrument label as a string

        Raises:
            ValueError: If the feature vector doesn't have exactly 33 elements
            RuntimeError: If the model hasn't been trained yet

        Examples:
            >>> model = Instrument()
            >>> dataset = [([1.0] * 33, "guitar"), ([2.0] * 33, "piano")]
            >>> model.learn(dataset)
            >>> prediction = model.predict([1.2] * 33)
        """
        if not self.is_trained:
            raise RuntimeError(
                "Model must be trained before making predictions. "
                "Call learn() first."
            )

        if len(feature_vector) != 33:
            raise ValueError(
                f"Feature vector has length {len(feature_vector)}, expected 33"
            )

        # Convert to numpy array and reshape for prediction
        X = np.array([feature_vector])
        prediction = self.classifier.predict(X)

        return prediction[0]

    def predict_proba(self, feature_vector: List[float]) -> np.ndarray:
        """
        Predict class probabilities for a given feature vector.

        Args:
            feature_vector: A list of 33 float values

        Returns:
            Array of class probabilities

        Raises:
            ValueError: If the feature vector doesn't have exactly 33 elements
            RuntimeError: If the model hasn't been trained yet

        Examples:
            >>> model = Instrument()
            >>> dataset = [([1.0] * 33, "guitar"), ([2.0] * 33, "piano")]
            >>> model.learn(dataset)
            >>> probabilities = model.predict_proba([1.2] * 33)
        """
        if not self.is_trained:
            raise RuntimeError(
                "Model must be trained before making predictions. "
                "Call learn() first."
            )

        if len(feature_vector) != 33:
            raise ValueError(
                f"Feature vector has length {len(feature_vector)}, expected 33"
            )

        # Convert to numpy array and reshape for prediction
        X = np.array([feature_vector])
        probabilities = self.classifier.predict_proba(X)

        return probabilities[0]
