#!/bin/bash
# Launch Jupyter notebook for soundapp

echo "🚀 Launching SoundApp Jupyter Notebook..."
echo ""

# Check if poetry is installed
if ! command -v poetry &> /dev/null; then
    echo "❌ Poetry is not installed. Please install it first:"
    echo "   curl -sSL https://install.python-poetry.org | python3 -"
    exit 1
fi

# Check if dependencies are installed
if [ ! -d ".venv" ] && [ ! -f "poetry.lock" ]; then
    echo "📦 Installing dependencies..."
    poetry install
    echo ""
fi

# Navigate to notebooks directory and launch
echo "📓 Opening notebooks/demo.ipynb..."
echo ""
echo "Your browser will open at http://localhost:8888"
echo "Press Ctrl+C to stop the notebook server"
echo ""

cd notebooks && poetry run jupyter notebook demo.ipynb
