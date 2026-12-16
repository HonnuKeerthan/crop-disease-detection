"""Select the project's crop classes from PlantVillage and build train/val/test splits.

Run from the project root:
    python -m ml.prepare_data --mode sample      # ~100 images/class, fast
    python -m ml.prepare_data --mode full        # every image of the selected classes
"""
import argparse
import json
import random
import shutil

from ml.config import CROPS, IMAGE_EXTENSIONS, PROCESSED_DIR, RAW_DIR, SEED


def find_class_root():
    """Locate the folder that holds the class folders (usually .../color)."""
    candidates = sorted(p for p in RAW_DIR.rglob("color") if p.is_dir())
    root = candidates[0] if candidates else RAW_DIR
    class_dirs = [d for d in root.iterdir() if d.is_dir() and "___" in d.name]
    if not class_dirs:
        raise SystemExit(
            f"No PlantVillage class folders found under {RAW_DIR}.\n"
            "Download the dataset first (see README, 'Dataset') and check `ls data/raw`."
        )
    return root


def list_images(folder):
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--per-class", type=int, default=100, help="images per class in sample mode")
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    args = parser.parse_args()

    root = find_class_root()
    class_dirs = [
        d for d in sorted(root.iterdir())
        if d.is_dir() and d.name.startswith(CROPS)
    ]
    print(f"Dataset root: {root}")
    print(f"Selected {len(class_dirs)} classes from crops: {', '.join(CROPS)}\n")

    for split in ("train", "val", "test"):
        shutil.rmtree(PROCESSED_DIR / split, ignore_errors=True)

    rng = random.Random(SEED)
    summary = {}
    for class_dir in class_dirs:
        images = list_images(class_dir)
        rng.shuffle(images)
        if args.mode == "sample":
            images = images[: args.per_class]

        n = len(images)
        n_test = max(1, int(n * args.test))
        n_val = max(1, int(n * args.val))
        splits = {
            "test": images[:n_test],
            "val": images[n_test:n_test + n_val],
            "train": images[n_test + n_val:],
        }
        for split, files in splits.items():
            out_dir = PROCESSED_DIR / split / class_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, out_dir / f.name)
        summary[class_dir.name] = {k: len(v) for k, v in splits.items()}
        print(f"{class_dir.name:<60} train={len(splits['train']):>5} val={len(splits['val']):>4} test={len(splits['test']):>4}")

    totals = {s: sum(v[s] for v in summary.values()) for s in ("train", "val", "test")}
    print(f"\nTOTAL  train={totals['train']}  val={totals['val']}  test={totals['test']}")
    (PROCESSED_DIR / "split_summary.json").write_text(
        json.dumps({"mode": args.mode, "totals": totals, "classes": summary}, indent=2)
    )
    print(f"Saved splits to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
