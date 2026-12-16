"""Train EfficientNetB4 (transfer learning) on the prepared splits.

Run from the project root:
    python -m ml.train                                  # sample-friendly defaults
    python -m ml.train --epochs-head 8 --epochs-finetune 10 --batch-size 16
    python -m ml.train --cpu                            # if the Apple GPU (Metal) causes errors
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

from ml.config import (CLASS_NAMES_PATH, IMG_SIZE, MODEL_PATH, MODELS_DIR,
                       PROCESSED_DIR, REPORTS_DIR, SEED)


def load_split(name, batch_size, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(
        PROCESSED_DIR / name,
        labels="inferred",
        label_mode="categorical",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=SEED,
    )
    class_names = ds.class_names
    return ds.prefetch(tf.data.AUTOTUNE), class_names


def build_model(num_classes):
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # Data augmentation (active only during training)
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(0.15)(x)
    x = layers.RandomZoom(0.15)(x)
    x = layers.RandomContrast(0.15)(x)

    # EfficientNetB4 expects raw 0-255 pixels; it rescales/normalizes internally.
    base = tf.keras.applications.EfficientNetB4(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="crop_disease_effnetb4"), base


def callbacks(best_so_far=None):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH), monitor="val_accuracy", save_best_only=True,
            initial_value_threshold=best_so_far, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]


def plot_curves(history_df, finetune_start):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        ax.plot(history_df[metric], label=f"train {metric}")
        ax.plot(history_df[f"val_{metric}"], label=f"validation {metric}")
        if finetune_start:
            ax.axvline(finetune_start - 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-head", type=int, default=5, help="epochs with frozen base")
    parser.add_argument("--epochs-finetune", type=int, default=5, help="epochs with top layers unfrozen")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--unfreeze", type=int, default=30, help="number of top base layers to fine-tune")
    parser.add_argument("--cpu", action="store_true", help="disable the GPU (Metal)")
    args = parser.parse_args()

    if args.cpu:
        tf.config.set_visible_devices([], "GPU")
    tf.keras.utils.set_random_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    train_ds, class_names = load_split("train", args.batch_size, shuffle=True)
    val_ds, val_classes = load_split("val", args.batch_size, shuffle=False)
    assert class_names == val_classes, "train/val class folders differ"
    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2))
    print(f"\n{len(class_names)} classes saved to {CLASS_NAMES_PATH}")

    model, base = build_model(len(class_names))

    # Phase 1: train only the new classification head
    print("\n=== Phase 1: training the classification head (base frozen) ===")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, callbacks=callbacks())
    frames = [pd.DataFrame(h1.history)]
    best_val = max(h1.history["val_accuracy"])

    # Phase 2: fine-tune the top layers of EfficientNetB4 with a small learning rate
    if args.epochs_finetune > 0:
        print("\n=== Phase 2: fine-tuning top layers of EfficientNetB4 ===")
        base.trainable = True
        for layer in base.layers[:-args.unfreeze]:
            layer.trainable = False
        for layer in base.layers:  # keep BatchNorm statistics frozen
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_finetune,
                       callbacks=callbacks(best_so_far=best_val))
        frames.append(pd.DataFrame(h2.history))

    history_df = pd.concat(frames, ignore_index=True)
    history_df.to_csv(REPORTS_DIR / "history.csv", index=False)
    plot_curves(history_df, finetune_start=len(frames[0]) if len(frames) > 1 else None)

    best_idx = history_df["val_accuracy"].idxmax()
    print("\n=== Training finished ===")
    print(f"Best epoch (overall index {best_idx + 1}):")
    print(f"  training accuracy   : {history_df.loc[best_idx, 'accuracy'] * 100:.2f}%")
    print(f"  validation accuracy : {history_df.loc[best_idx, 'val_accuracy'] * 100:.2f}%")
    print(f"Best model saved to {MODEL_PATH}")
    print("Next: python -m ml.evaluate")


if __name__ == "__main__":
    main()
