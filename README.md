# soundapp

A Python library for soundapp.

## Installation

```bash
pip install soundapp
```

For development installation:

```bash
git clone https://github.com/yourusername/soundapp.git
cd soundapp
poetry install
```

## Quick Start

### Using Python

```python
from soundapp import process_wav_file, Instrument

# Process a WAV file to extract features
features = process_wav_file("audio.wav")
print(f"Extracted {len(features)} feature vectors")

# Train an instrument classifier
model = Instrument()
dataset = [
    (features[0].tolist(), "guitar"),
    (features[1].tolist(), "piano"),
]
model.learn(dataset)

# Make predictions
prediction = model.predict(features[2].tolist())
print(f"Predicted instrument: {prediction}")
```

### Using Jupyter Notebook

For an interactive experience with visualizations:

**Quick Start (Recommended):**
```bash
./run_notebook.sh
```

**Manual Method:**
```bash
# Install dependencies
poetry install

# Launch Jupyter
poetry run jupyter notebook

# Open notebooks/demo.ipynb
```

The demo notebook includes:
- WAV file processing with FFT analysis
- Feature visualization with matplotlib
- Step-by-step model training
- Interactive predictions
- Real-time audio feature plots
- Probability distribution charts

## Features

- **WAV Processing**: Extract FFT-based feature vectors from audio files
- **Instrument Classification**: Train ML models to recognize instruments
- **Flexible Feature Extraction**: Configurable number of features (default: 33)
- **Jupyter Integration**: Interactive notebooks for experimentation
- **Train/Test Pipeline**: Automated training with evaluation metrics
- **Easy Data Management**: Just add WAV files to `data/` directory

## Development

### Setup Development Environment

```bash
# Clone the repository
git clone https://github.com/yourusername/soundapp.git
cd soundapp

# Install dependencies and create virtual environment
poetry install

# Install pre-commit hooks
poetry run pre-commit install
```

### Running Tests

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=soundapp --cov-report=html

# Run specific test file
poetry run pytest tests/test_soundapp.py
```

### Using Jupyter Notebooks

```bash
# Launch Jupyter Notebook
poetry run jupyter notebook

# Or use Jupyter Lab
poetry run jupyter lab

# Or use make command
make notebook

# The demo notebook is located at:
# notebooks/demo.ipynb
```

### Training a Model

Train an instrument classifier on your audio files:

```bash
# Place WAV files in data/ directory, then:
make train

# Or run directly:
python3 train_model.py
```

The training script will:
- Process all WAV files in the `data/` directory
- Extract features using FFT
- Perform 70/30 train/test split
- Train a Gaussian Process Classifier
- Report accuracy, precision, recall, and confusion matrix

See [TRAINING_RESULTS.md](TRAINING_RESULTS.md) for detailed results.

### Code Quality

```bash
# Format code with black
poetry run black src tests

# Lint with ruff
poetry run ruff check src tests

# Type check with mypy
poetry run mypy src
```

## Documentation

Full documentation is available at [https://soundapp.readthedocs.io](https://soundapp.readthedocs.io)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Authors

- Your Name - Initial work

## Acknowledgments

- Acknowledgment 1
- Acknowledgment 2
