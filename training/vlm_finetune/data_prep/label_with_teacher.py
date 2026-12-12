#!/usr/bin/env python3
"""
Phase 2b: Label food images using a teacher model (Gemini 2.5 Pro).

Sends each image to the teacher with our prompt template and collects
structured JSON labels. Validates output and cross-references against
recipe priors.

Usage:
    python label_with_teacher.py \
        --manifest ~/media/foodtracker/datasets/gemma-finetune/manifest.json \
        --output ~/media/foodtracker/datasets/gemma-finetune/teacher_labels.jsonl

Requires GOOGLE_API_KEY env var for Gemini API access.
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

from google import genai

# Recipe priors for cross-validation
_PRIORS_PATH = Path(__file__).parents[3] / "scripts" / "dspy-eval" / "data" / "recipe_priors.json"

# The prompt template — matches our eval prompt so training/eval use the same format
TEACHER_PROMPT = (
    'JSON format: {"dishes":[{"name":string,"ingredients":[{"name":string,"amount_g":number}]}]}\n\n'
    "You are a professional nutritionist analyzing a food photo. "
    "Identify each dish and list ALL visible and likely ingredients with realistic gram estimates. "
    "Use simple, common ingredient names (e.g., 'rice' not 'cooked white jasmine rice'). "
    "Be thorough — include oils, sauces, and garnishes. "
    "Return ONLY valid JSON, no markdown fences."
)


def load_recipe_priors() -> dict:
    if _PRIORS_PATH.exists():
        return json.loads(_PRIORS_PATH.read_text())
    print(f"WARN: recipe priors not found at {_PRIORS_PATH}")
    return {}


def validate_label(label: dict) -> bool:
    """Check that a teacher label has valid structure."""
    if not isinstance(label, dict):
        return False
    dishes = label.get("dishes", [])
    if not isinstance(dishes, list) or len(dishes) == 0:
        return False
    for dish in dishes:
        if not isinstance(dish, dict):
            return False
        if "name" not in dish or "ingredients" not in dish:
            return False
        if not isinstance(dish["ingredients"], list) or len(dish["ingredients"]) == 0:
            return False
        for ing in dish["ingredients"]:
            if not isinstance(ing, dict):
                return False
            if "name" not in ing or "amount_g" not in ing:
                return False
            try:
                weight = float(ing["amount_g"])
                if weight <= 0 or weight > 5000:
                    return False
            except (TypeError, ValueError):
                return False
    return True


def cross_validate_with_priors(label: dict, priors: dict) -> list[str]:
    """Check teacher labels against recipe priors, return warnings."""
    warnings = []
    for dish in label.get("dishes", []):
        dish_name = dish.get("name", "").lower().strip()
        # Try to find a matching prior
        matched_prior = None
        for prior_name in priors:
            if prior_name.lower() in dish_name or dish_name in prior_name.lower():
                matched_prior = priors[prior_name]
                break

        if matched_prior and "ingredients" in matched_prior:
            for ing in dish.get("ingredients", []):
                ing_name = ing.get("name", "").lower()
                weight = float(ing.get("amount_g", 0))
                # Check against prior ranges
                for prior_ing, prior_range in matched_prior["ingredients"].items():
                    if prior_ing.lower() in ing_name or ing_name in prior_ing.lower():
                        min_g = prior_range.get("min_g", 0)
                        max_g = prior_range.get("max_g", 9999)
                        # Allow 2x tolerance
                        if weight < min_g * 0.5 or weight > max_g * 2.0:
                            warnings.append(
                                f"{dish_name}/{ing_name}: {weight}g outside "
                                f"prior range [{min_g}-{max_g}g]"
                            )
    return warnings


def label_image(client: genai.Client, image_path: Path, model: str) -> dict | None:
    """Send an image to the teacher model and get structured JSON back."""
    img_bytes = image_path.read_bytes()
    b64 = base64.b64encode(img_bytes).decode()
    mime = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"

    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                genai.types.Part.from_bytes(data=img_bytes, mime_type=mime),
                genai.types.Part.from_text(text=TEACHER_PROMPT),
            ],
            config=genai.types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1024,
            ),
        )
        raw_text = response.text.strip()

        # Strip markdown fences if present
        if raw_text.startswith("```"):
            lines = raw_text.split("\n")
            raw_text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        print(f"    JSON parse error: {e}")
        return None
    except Exception as e:
        print(f"    API error: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Label food images with teacher model")
    parser.add_argument(
        "--manifest", type=Path, required=True,
        help="Path to manifest.json from collect_images.py",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output JSONL file for teacher labels",
    )
    parser.add_argument(
        "--model", type=str, default="gemini-2.5-pro",
        help="Teacher model name",
    )
    parser.add_argument(
        "--max-images", type=int, default=None,
        help="Limit number of images to label (for testing)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip images that already have labels in the output file",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY env var required")
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    priors = load_recipe_priors()

    manifest = json.loads(args.manifest.read_text())
    manifest_dir = args.manifest.parent

    # Resume support: load existing labels
    existing_paths = set()
    if args.resume and args.output.exists():
        with open(args.output) as f:
            for line in f:
                entry = json.loads(line)
                existing_paths.add(entry["image_path"])
        print(f"Resuming: {len(existing_paths)} already labeled")

    if args.max_images:
        manifest = manifest[:args.max_images]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"

    stats = {"total": 0, "success": 0, "parse_fail": 0, "validation_fail": 0, "warnings": 0}

    with open(args.output, mode) as out_f:
        for i, entry in enumerate(manifest):
            img_rel = entry["image_path"]
            if img_rel in existing_paths:
                continue

            img_path = manifest_dir / img_rel
            if not img_path.exists():
                print(f"  [{i+1}/{len(manifest)}] SKIP (missing): {img_rel}")
                continue

            print(f"  [{i+1}/{len(manifest)}] {img_rel} ... ", end="", flush=True)
            stats["total"] += 1

            label = label_image(client, img_path, args.model)

            if label is None:
                stats["parse_fail"] += 1
                print("PARSE_FAIL")
                continue

            if not validate_label(label):
                stats["validation_fail"] += 1
                print("VALIDATION_FAIL")
                continue

            warnings = cross_validate_with_priors(label, priors)
            if warnings:
                stats["warnings"] += len(warnings)
                print(f"OK (warnings: {len(warnings)})")
                for w in warnings[:3]:
                    print(f"    WARN: {w}")
            else:
                print("OK")

            out_entry = {
                "image_path": img_rel,
                "food101_label": entry.get("food101_label"),
                "teacher_label": label,
                "prior_warnings": warnings,
            }
            out_f.write(json.dumps(out_entry) + "\n")
            out_f.flush()
            stats["success"] += 1

            # Rate limiting
            time.sleep(0.5)

    print(f"\nDone: {stats}")


if __name__ == "__main__":
    main()
