"""soundapp - A Python library for soundapp."""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import main components here to make them available at package level
from .core import process_wav_file, Instrument

__all__ = [
    "__version__",
    "process_wav_file",
    "Instrument",
]
