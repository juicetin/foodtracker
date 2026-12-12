#!/usr/bin/env python3
"""
Phase 2b (Claude variant): Merge batch label files from Claude sub-agents
into a single teacher_labels.jsonl.

The actual labeling is done by Claude sub-agents that read images and
produce JSON labels. This script merges their batch outputs.

Usage:
    python label_with_claude.py merge \
        --batch-dir ~/media/foodtracker/datasets/gemma-finetune/claude_batches \
        --output ~/media/foodtracker/datasets/gemma-finetune/teacher_labels.jsonl
"""

import argparse
import json
from pathlib import Path


def merge_batches(batch_dir: Path, output: Path):
    """Merge all batch JSONL files into a single teacher_labels.jsonl."""
    batch_files = sorted(batch_dir.glob("batch_*.jsonl"))
    print(f"Found {len(batch_files)} batch files in {batch_dir}")

    all_entries = []
    seen_images = set()
    stats = {"total": 0, "duplicates": 0, "invalid": 0}

    for bf in batch_files:
        with open(bf) as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    print(f"  WARN: invalid JSON in {bf.name}:{line_num}")
                    stats["invalid"] += 1
                    continue

                img_path = entry.get("image_path", "")
                if img_path in seen_images:
                    stats["duplicates"] += 1
                    continue

                # Validate structure
                label = entry.get("teacher_label", {})
                dishes = label.get("dishes", [])
                if not dishes:
                    stats["invalid"] += 1
                    continue

                valid = True
                for dish in dishes:
                    if not dish.get("name") or not dish.get("ingredients"):
                        valid = False
                        break
                    for ing in dish["ingredients"]:
                        if not ing.get("name") or not isinstance(ing.get("amount_g"), (int, float)):
                            valid = False
                            break
                        if ing["amount_g"] <= 0 or ing["amount_g"] > 5000:
                            valid = False
                            break

                if not valid:
                    stats["invalid"] += 1
                    continue

                seen_images.add(img_path)
                all_entries.append(entry)
                stats["total"] += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        for entry in all_entries:
            f.write(json.dumps(entry) + "\n")

    print(f"\nMerged: {stats['total']} valid labels")
    print(f"Duplicates skipped: {stats['duplicates']}")
    print(f"Invalid entries: {stats['invalid']}")
    print(f"Output: {output}")


def split_manifest(manifest_path: Path, batch_dir: Path, batch_size: int):
    """Split manifest into batch files for sub-agent processing."""
    manifest = json.loads(manifest_path.read_text())
    batch_dir.mkdir(parents=True, exist_ok=True)

    batches = []
    for i in range(0, len(manifest), batch_size):
        batch = manifest[i:i + batch_size]
        batch_file = batch_dir / f"manifest_batch_{i // batch_size:04d}.json"
        with open(batch_file, "w") as f:
            json.dump(batch, f, indent=2)
        batches.append(batch_file)

    print(f"Split {len(manifest)} images into {len(batches)} batches of ~{batch_size}")
    return batches


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")

    split_cmd = sub.add_parser("split", help="Split manifest into batches")
    split_cmd.add_argument("--manifest", type=Path, required=True)
    split_cmd.add_argument("--batch-dir", type=Path, required=True)
    split_cmd.add_argument("--batch-size", type=int, default=50)

    merge_cmd = sub.add_parser("merge", help="Merge batch label files")
    merge_cmd.add_argument("--batch-dir", type=Path, required=True)
    merge_cmd.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "split":
        split_manifest(args.manifest, args.batch_dir, args.batch_size)
    elif args.command == "merge":
        merge_batches(args.batch_dir, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
