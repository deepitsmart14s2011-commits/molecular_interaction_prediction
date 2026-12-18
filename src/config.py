
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Model directory
MODEL_DIR = BASE_DIR / "models"

# Report directories
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# Create directories automatically
for folder in [
    RAW_DIR,
    PROCESSED_DIR,
    MODEL_DIR,
    FIGURES_DIR,
    METRICS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

# Dataset files
RAW_DATA_PATH = RAW_DIR / "davis.csv"
CLEAN_DATA_PATH = PROCESSED_DIR / "cleaned_davis.csv"

# Model files
MODEL_PATH = MODEL_DIR / "molecular_interaction_model.pth"
VOCAB_PATH = MODEL_DIR / "vocabulary.json"

ENCODED_DATA_PATH = PROCESSED_DIR / "encoded_davis.npz"