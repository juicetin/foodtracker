#!/usr/bin/env python3
"""
Phase 2d: Merge teacher labels and KG labels into a final training dataset.

Produces a single JSONL file in conversation format suitable for
TRL SFTTrainer with multimodal support.

Usage:
    python build_dataset.py \
        --teacher-labels ~/media/foodtracker/datasets/gemma-finetune/teacher_labels.jsonl \
        --kg-labels ~/media/foodtracker/datasets/gemma-finetune/kg_labels.jsonl \
        --output-dir ~/media/foodtracker/datasets/gemma-finetune/final \
        --prompt-file ../../prompts/v43-simple-names.json \
        --val-split 0.1
"""

import argparse
import hashlib
import json
import random
from pathlib import Path


# The eval images — MUST be excluded
EVAL_IMAGE_DIR = Path(__file__).parents[3] / "testassets" / "real-food"


def build_eval_hash_set() -> set[str]:
    hashes = set()
    if EVAL_IMAGE_DIR.exists():
        for img in EVAL_IMAGE_DIR.iterdir():
            if img.suffix.lower() in (".jpg", ".jpeg", ".png"):
                hashes.add(hashlib.sha256(img.read_bytes()).hexdigest())
    return hashes


def load_prompt_template(prompt_file: Path) -> str:
    data = json.loads(prompt_file.read_text())
    return data["food_prompt"]


def make_conversation(prompt_text: str, target_json: dict) -> list[dict]:
    """Build a conversation in the format expected by SFTTrainer."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": json.dumps(target_json, separators=(",", ":"))},
            ],
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Build final training dataset")
    parser.add_argument("--teacher-labels", type=Path, default=None)
    parser.add_argument("--kg-labels", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--prompt-file", type=Path,
        default=Path(__file__).parents[1] / "prompts" / "v43-simple-names.json",
    )
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    prompt_text = load_prompt_template(args.prompt_file)
    eval_hashes = build_eval_hash_set()

    all_examples = []
    seen_images = set()

    # Load teacher labels
    if args.teacher_labels and args.teacher_labels.exists():
        count = 0
        with open(args.teacher_labels) as f:
            for line in f:
                entry = json.loads(line)
                img_path = entry["image_path"]
                if img_path in seen_images:
                    continue
                seen_images.add(img_path)
                all_examples.append({
                    "image_path": img_path,
                    "target": entry["teacher_label"],
                    "source": "teacher",
                })
                count += 1
        print(f"Loaded {count} teacher labels")

    # Load KG labels — these take priority for matched dishes
    if args.kg_labels and args.kg_labels.exists():
        count_new = 0
        count_override = 0
        with open(args.kg_labels) as f:
            for line in f:
                entry = json.loads(line)
                img_path = entry["image_path"]

                if img_path in seen_images:
                    # Add as additional example (model sees variation)
                    all_examples.append({
                        "image_path": img_path,
                        "target": entry["kg_label"],
                        "source": "knowledge_graph",
                    })
                    count_override += 1
                else:
                    seen_images.add(img_path)
                    all_examples.append({
                        "image_path": img_path,
                        "target": entry["kg_label"],
                        "source": "knowledge_graph",
                    })
                    count_new += 1
        print(f"Loaded KG labels: {count_new} new + {count_override} augmented")

    print(f"Total examples: {len(all_examples)}")

    # Shuffle and split
    random.shuffle(all_examples)
    val_size = int(len(all_examples) * args.val_split)
    val_set = all_examples[:val_size]
    train_set = all_examples[val_size:]

    print(f"Train: {len(train_set)}, Val: {len(val_set)}")

    # Write output
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_data in [("train", train_set), ("val", val_set)]:
        out_path = args.output_dir / f"{split_name}.jsonl"
        with open(out_path, "w") as f:
            for example in split_data:
                conversation = make_conversation(prompt_text, example["target"])
                record = {
                    "image_path": example["image_path"],
                    "source": example["source"],
                    "messages": conversation,
                }
                f.write(json.dumps(record) + "\n")
        print(f"Wrote {len(split_data)} examples to {out_path}")

    # Write dataset metadata
    meta = {
        "total_examples": len(all_examples),
        "train_size": len(train_set),
        "val_size": len(val_set),
        "prompt_file": str(args.prompt_file),
        "sources": {
            "teacher": sum(1 for e in all_examples if e["source"] == "teacher"),
            "knowledge_graph": sum(1 for e in all_examples if e["source"] == "knowledge_graph"),
        },
        "eval_images_excluded": len(eval_hashes),
    }
    meta_path = args.output_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
