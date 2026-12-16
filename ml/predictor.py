"""Loads the trained model once and predicts the disease class of one leaf image."""
import json
import threading

import numpy as np
from PIL import Image, ImageOps

from ml.config import CLASS_NAMES_PATH, IMG_SIZE, MODEL_PATH, normalize


class ModelNotFoundError(RuntimeError):
    """Raised when the trained model has not been created yet."""


class Predictor:
    def __init__(self):
        self._model = None
        self.class_names = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return
        if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
            raise ModelNotFoundError(
                "The trained model was not found. Train it first: "
                "python -m ml.prepare_data, then python -m ml.train."
            )
        import tensorflow as tf  # imported lazily so the web app starts fast
        self._model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        self.class_names = json.loads(CLASS_NAMES_PATH.read_text())

    def predict(self, image_path, top_k=3):
        """Return the top_k predictions as a list of dicts, best first."""
        with self._lock:
            self._load()
            img = Image.open(image_path)
            img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            batch = np.asarray(img, dtype="float32")[None, ...]  # raw 0-255, model normalizes internally
            probs = self._model.predict(batch, verbose=0)[0]
        order = np.argsort(probs)[::-1][:top_k]
        return [
            {
                "class_name": self.class_names[i],
                "class_key": normalize(self.class_names[i]),
                "confidence": float(probs[i] * 100),
            }
            for i in order
        ]


_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor
