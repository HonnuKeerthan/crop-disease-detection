"""Shared paths and settings for all ML scripts and the web app."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MODEL_PATH = MODELS_DIR / "crop_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

IMG_SIZE = 380  # EfficientNetB4 native input size
SEED = 42

# Crops used in this project (folder-name prefixes in PlantVillage)
CROPS = ("Apple", "Corn", "Grape", "Pepper", "Potato", "Tomato")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def normalize(name: str) -> str:
    """'Tomato___Late_blight' -> 'tomato_late_blight' (same key used in disease_info.json)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
