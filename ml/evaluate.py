"""Evaluate the saved model on the held-out TEST split.

Run from the project root:   python -m ml.evaluate
Outputs (in reports/): classification_report.txt, confusion_matrix.png, metrics.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from ml.config import (CLASS_NAMES_PATH, IMG_SIZE, MODEL_PATH, PROCESSED_DIR,
                       REPORTS_DIR)


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run: python -m ml.train")
    REPORTS_DIR.mkdir(exist_ok=True)
    class_names = json.loads(CLASS_NAMES_PATH.read_text())

    test_ds = tf.keras.utils.image_dataset_from_directory(
        PROCESSED_DIR / "test",
        labels="inferred",
        label_mode="int",
        class_names=class_names,  # same class order as training
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=16,
        shuffle=False,
    )
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds, verbose=1), axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    print(f"\nTest accuracy: {accuracy * 100:.2f}%  ({len(y_true)} test images)\n")
    print(report)
    (REPORTS_DIR / "classification_report.txt").write_text(
        f"Test accuracy: {accuracy * 100:.2f}% ({len(y_true)} images)\n\n{report}"
    )
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps({"test_accuracy": float(accuracy), "test_images": int(len(y_true))}, indent=2)
    )

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(15, 13))
    sns.heatmap(cm_norm, cmap="Greens", vmin=0, vmax=1, ax=ax,
                xticklabels=class_names, yticklabels=class_names, cbar_kws={"label": "share of true class"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalized)")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Saved reports to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
