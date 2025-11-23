# Jupyter Notebook Setup Guide

The soundapp project is now configured for easy testing and experimentation in Jupyter notebooks!

## What's Been Added

### 1. Dependencies
- **jupyter** - Jupyter metapackage
- **notebook** - Jupyter Notebook interface
- **matplotlib** - Plotting and visualization
- **ipykernel** - Python kernel for Jupyter

### 2. Demo Notebook (`notebooks/demo.ipynb`)

A comprehensive 8-part interactive tutorial covering:

1. **Creating Sample WAV Files** - Generate synthetic audio with different instruments
2. **Processing WAV Files** - Extract FFT-based feature vectors
3. **Visualizing Features** - Plot frequency signatures with matplotlib
4. **Building Training Datasets** - Prepare data for machine learning
5. **Training the Classifier** - Use Gaussian Process Classifier
6. **Making Predictions** - Test the model with new data
7. **Visualizing Results** - Interactive probability charts
8. **Testing Your Own Audio** - Process your own WAV files

### 3. Launch Script (`run_notebook.sh`)

A convenience script that:
- Checks for Poetry installation
- Installs dependencies if needed
- Opens the demo notebook directly

### 4. Documentation
- Updated main `README.md` with Jupyter instructions
- Created `notebooks/README.md` with detailed guide
- Added troubleshooting tips

## Getting Started

### Option 1: Quick Start (Recommended)

```bash
./run_notebook.sh
```

This will:
1. Verify Poetry is installed
2. Install dependencies if needed
3. Launch Jupyter Notebook
4. Open `demo.ipynb` automatically

### Option 2: Manual Launch

```bash
# Install dependencies
poetry install

# Launch Jupyter Notebook
poetry run jupyter notebook

# Navigate to notebooks/demo.ipynb in the browser
```

### Option 3: Jupyter Lab

For a more modern interface:

```bash
poetry install
poetry run jupyter lab
```

## Using the Demo Notebook

1. **Run All Cells**: Press `Shift+Enter` on each cell, or use `Kernel > Restart & Run All`
2. **Modify Parameters**: Experiment with different frequencies, durations, or feature counts
3. **Test Your Audio**: Replace sample files with your own WAV recordings
4. **Visualize Results**: All plots are interactive and can be saved

## Expected Output

When you run the notebook, you'll see:
- 📊 Feature vector plots for guitar, piano, and violin
- 📈 Probability distribution charts
- ✓ Training success confirmation
- 🎵 Predictions with confidence scores

## Troubleshooting

### "Kernel not found" Error

```bash
poetry run python -m ipykernel install --user --name soundapp
```

### Import Errors

Make sure you're running from the Poetry environment:

```bash
poetry run jupyter notebook
```

### Port Already in Use

If port 8888 is busy:

```bash
poetry run jupyter notebook --port 8889
```

## Next Steps

After completing the demo:

1. **Process Real Audio**: Use actual instrument recordings
2. **Expand Training Data**: Add more samples for better accuracy
3. **Try Different Features**: Modify the feature count (default: 33)
4. **Compare Algorithms**: Test other scikit-learn classifiers
5. **Add More Instruments**: Expand beyond guitar, piano, violin

## Files Structure

```
soundapp/
├── notebooks/
│   ├── demo.ipynb          # Main demonstration notebook
│   └── README.md           # Notebook-specific documentation
├── run_notebook.sh         # Quick launch script
├── pyproject.toml          # Updated with Jupyter dependencies
└── JUPYTER_SETUP.md        # This file
```

## Tips for Best Experience

1. **Clear Output**: Use `Cell > All Output > Clear` before committing notebooks
2. **Save Frequently**: Notebooks auto-save, but manual saves are safer
3. **Restart Kernel**: Use `Kernel > Restart` if things get stuck
4. **Export Results**: Save plots using `plt.savefig()` if needed
5. **Share Notebooks**: Notebooks can be viewed on GitHub without running them

## Common Tasks

### Add a New Notebook

1. Create `notebooks/your_notebook.ipynb`
2. Import soundapp: `from soundapp import process_wav_file, Instrument`
3. Start coding!

### Install Additional Packages

```bash
poetry add package-name
```

### Update Dependencies

```bash
poetry update
```

## Support

For issues or questions:
- Check `notebooks/README.md` for detailed instructions
- Review test cases in `tests/test_soundapp.py` for examples
- Consult the main `README.md` for API documentation

Happy experimenting! 🎵🔬
