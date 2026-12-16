"""Stage 1 verification: checks that the environment is ready for the project."""
import sys
import importlib

print(f"Python: {sys.version.split()[0]}")
if sys.version_info[:2] != (3, 10):
    print("  WARNING: expected Python 3.10")

packages = [
    "tensorflow", "numpy", "pandas", "matplotlib", "seaborn",
    "sklearn", "PIL", "flask", "flask_login", "reportlab",
]
failed = []
for name in packages:
    try:
        module = importlib.import_module(name)
        print(f"  OK   {name} {getattr(module, '__version__', 'ok')}")
    except Exception as exc:
        print(f"  FAIL {name}: {exc}")
        failed.append(name)

if failed:
    print("\nSome packages failed. Re-run: pip install -r requirements.txt")
    sys.exit(1)

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
print(f"\nGPU devices: {gpus if gpus else 'none (CPU training will be used)'}")

print("\nBuilding EfficientNetB4 with ImageNet weights (first run downloads ~70 MB)...")
base = tf.keras.applications.EfficientNetB4(
    include_top=False, weights="imagenet", input_shape=(380, 380, 3)
)
print(f"  OK   EfficientNetB4 loaded, output shape: {base.output_shape}")
print("\nAll checks passed. Environment is ready.")
