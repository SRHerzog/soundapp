# SoundApp Notebooks

This directory contains Jupyter notebooks for interactive exploration and testing of the soundapp package.

## Getting Started

### 1. Install Dependencies

From the project root directory:

```bash
poetry install
```

This will install all required dependencies including Jupyter, matplotlib, and the soundapp package itself.

### 2. Launch Jupyter

```bash
poetry run jupyter notebook
```

Or for Jupyter Lab:

```bash
poetry run jupyter lab
```

Your browser will open automatically at `http://localhost:8888`

### 3. Open the Demo Notebook

Click on `demo.ipynb` to open the demonstration notebook.

## Available Notebooks

### demo.ipynb

A comprehensive demonstration notebook that covers:

1. **Creating Sample WAV Files** - Generate synthetic audio with different frequency characteristics
2. **Processing WAV Files** - Extract 33-dimensional feature vectors using FFT
3. **Visualizing Features** - Plot frequency signatures for different instruments
4. **Building Training Datasets** - Prepare data for machine learning
5. **Training the Classifier** - Use Gaussian Process Classifier to recognize instruments
6. **Making Predictions** - Test the trained model and view probabilities
7. **Visualization** - Interactive plots showing classification results

## Running the Notebook

Simply execute each cell in order by pressing `Shift+Enter` or clicking the "Run" button.

The notebook will:
- Create sample WAV files
- Extract features
- Train a model
- Make predictions
- Display visualizations
- Clean up temporary files

## Tips

- **Run All Cells**: Use `Kernel > Restart & Run All` to execute the entire notebook
- **Experiment**: Modify parameters like frequencies, durations, or number of features
- **Use Your Own Audio**: Replace the sample files with your own WAV files
- **Save Your Work**: The notebook autosaves, but use `File > Save` to be sure

## Troubleshooting

### Kernel Issues

If you see "Kernel not found" errors:

```bash
poetry run python -m ipykernel install --user --name soundapp
```

### Import Errors

Make sure you're running the notebook from within the poetry environment:

```bash
poetry run jupyter notebook
```

### Audio File Issues

- WAV files must be valid and readable
- Supported formats: mono or stereo, various sample rates
- Minimum duration: 1 second (for at least one feature vector)

## Next Steps

After exploring the demo notebook, try:

1. Processing your own audio recordings
2. Training on real instrument samples
3. Experimenting with different feature counts
4. Adding more instrument categories
5. Comparing different ML algorithms

## Need Help?

- Check the [main README](../README.md) for general documentation
- Review the [API documentation](../docs/index.md)
- Examine the [test cases](../tests/test_soundapp.py) for usage examples
