#!/usr/bin/env python3
"""
Phase 2a: Collect food images from public datasets.

Downloads Food-101 via HuggingFace datasets and subsamples relevant categories.
Computes SHA256 hashes of the 56 eval images to ensure zero training contamination.

Usage:
    python collect_images.py --output-dir ~/media/foodtracker/datasets/gemma-finetune
    python collect_images.py --samples-per-class 75 --output-dir /path/to/output
"""

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset
from PIL import Image


# The 56 eval images must NEVER appear in training data
EVAL_IMAGE_DIR = Path(__file__).parents[3] / "testassets" / "real-food"


def compute_image_hash(path: Path) -> str:
    """SHA256 hash of image file for contamination detection."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_eval_hash_set() -> set[str]:
    """Hash all eval images for exclusion."""
    hashes = set()
    if EVAL_IMAGE_DIR.exists():
        for img in EVAL_IMAGE_DIR.iterdir():
            if img.suffix.lower() in (".jpg", ".jpeg", ".png"):
                hashes.add(compute_image_hash(img))
    print(f"Built exclusion set: {len(hashes)} eval image hashes")
    return hashes


# Food-101 categories most relevant to our Asian/Western food tracking use case
PRIORITY_CATEGORIES = [
    # Asian
    "fried_rice", "ramen", "sushi", "pad_thai", "spring_rolls",
    "dumplings", "edamame", "miso_soup", "sashimi",
    "fried_noodles", "hot_and_sour_soup", "wonton_soup",
    # Western
    "pizza", "hamburger", "steak", "caesar_salad",
    "french_fries", "grilled_salmon", "omelette", "pancakes",
    "spaghetti_bolognese", "spaghetti_carbonara", "lasagna",
    "club_sandwich", "greek_salad", "french_toast",
    # Indian/SE Asian
    "chicken_curry", "samosa", "bibimbap",
    # General
    "eggs_benedict", "breakfast_burrito", "tacos",
    "fish_and_chips", "garlic_bread", "nachos",
    "pulled_pork_sandwich", "pork_chop", "grilled_cheese_sandwich",
    "chicken_wings", "clam_chowder", "lobster_bisque",
    # Desserts/other (lower priority but still useful)
    "apple_pie", "chocolate_cake", "ice_cream", "waffles",
    "fruit_salad",
]


def collect_food101(output_dir: Path, samples_per_class: int, eval_hashes: set[str]):
    """Download Food-101 and subsample."""
    print("Loading Food-101 dataset from HuggingFace...")
    ds = load_dataset("ethz/food101", split="train")

    # Get class names
    class_names = ds.features["label"].names
    print(f"Food-101 has {len(class_names)} classes, {len(ds)} images total")

    # Map priority categories to Food-101 label indices
    priority_indices = {}
    for cat in PRIORITY_CATEGORIES:
        if cat in class_names:
            priority_indices[class_names.index(cat)] = cat

    # Also include all remaining categories at lower count
    remaining_indices = {}
    for idx, name in enumerate(class_names):
        if idx not in priority_indices:
            remaining_indices[idx] = name

    print(f"Priority categories matched: {len(priority_indices)}/{len(PRIORITY_CATEGORIES)}")

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    skipped_hash = 0

    # Collect priority categories
    counts = {}
    for example in ds:
        label_idx = example["label"]
        label_name = class_names[label_idx]

        # Determine target count
        if label_idx in priority_indices:
            target = samples_per_class
        elif label_idx in remaining_indices:
            target = max(10, samples_per_class // 3)
        else:
            continue

        if counts.get(label_name, 0) >= target:
            continue

        # Save image
        img: Image.Image = example["image"]
        count = counts.get(label_name, 0)
        filename = f"{label_name}_{count:04d}.jpg"
        img_path = images_dir / filename

        # Save to temp, hash, check exclusion
        img.save(img_path, "JPEG", quality=90)
        img_hash = compute_image_hash(img_path)
        if img_hash in eval_hashes:
            img_path.unlink()
            skipped_hash += 1
            continue

        manifest.append({
            "image_path": f"images/{filename}",
            "food101_label": label_name,
            "image_hash": img_hash,
        })
        counts[label_name] = count + 1

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    total = len(manifest)
    categories = len(counts)
    print(f"\nCollected {total} images across {categories} categories")
    print(f"Skipped {skipped_hash} images matching eval set hashes")
    print(f"Manifest: {manifest_path}")
    print(f"Images: {images_dir}")

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Collect food images for fine-tuning")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path.home() / "media" / "foodtracker" / "datasets" / "gemma-finetune",
        help="Output directory (use NVMe, not /tmp)",
    )
    parser.add_argument(
        "--samples-per-class", type=int, default=75,
        help="Number of images per priority category",
    )
    args = parser.parse_args()

    eval_hashes = build_eval_hash_set()
    collect_food101(args.output_dir, args.samples_per_class, eval_hashes)


if __name__ == "__main__":
    main()
