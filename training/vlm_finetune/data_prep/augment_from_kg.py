#!/usr/bin/env python3
"""
Phase 2c: Augment training data using the food knowledge graph.

For Food-101 images where the category maps to a KG dish, use the KG's
ingredient/weight data as the training target. This provides higher-quality
labels than LLM teacher for well-known dishes.

Usage:
    python augment_from_kg.py \
        --manifest ~/media/foodtracker/datasets/gemma-finetune/manifest.json \
        --output ~/media/foodtracker/datasets/gemma-finetune/kg_labels.jsonl
"""

import argparse
import json
import sqlite3
from difflib import SequenceMatcher
from pathlib import Path


# KG database path
_KG_DB_PATH = Path(__file__).parents[3] / "knowledge-graph" / "food-knowledge.db"


def fuzzy_match(a: str, b: str, threshold: float = 0.6) -> bool:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= threshold


def load_kg_dishes(db_path: Path) -> dict:
    """Load all dishes with ingredients from the knowledge graph."""
    if not db_path.exists():
        print(f"WARN: KG database not found at {db_path}")
        return {}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    # Get all dishes with their canonical recipe ingredients
    # Schema: dish -> recipe -> recipe_ingredient
    dishes = {}
    rows = conn.execute(
        """
        SELECT d.id, d.canonical_name, c.name AS cuisine_name
        FROM dish d
        LEFT JOIN dish_category dc ON d.category_id = dc.id
        LEFT JOIN cuisine c ON dc.cuisine_id = c.id
        """
    ).fetchall()
    for row in rows:
        dishes[row["id"]] = {
            "name": row["canonical_name"],
            "cuisine": row["cuisine_name"] or "",
            "ingredients": [],
        }

    # Get ingredients via recipe -> recipe_ingredient (prefer canonical recipe)
    ing_rows = conn.execute(
        """
        SELECT r.dish_id, ri.ingredient_name, ri.quantity_grams
        FROM recipe r
        JOIN recipe_ingredient ri ON ri.recipe_id = r.id
        WHERE r.is_canonical = 1
        """
    ).fetchall()
    # Track which dishes got canonical recipe data
    canonical_dishes = set()
    for row in ing_rows:
        dish_id = row["dish_id"]
        if dish_id in dishes:
            dishes[dish_id]["ingredients"].append({
                "name": row["ingredient_name"],
                "amount_g": row["quantity_grams"],
            })
            canonical_dishes.add(dish_id)

    # For dishes without canonical recipes, fall back to any recipe
    remaining = set(dishes.keys()) - canonical_dishes
    if remaining:
        placeholders = ",".join("?" * len(remaining))
        fallback_rows = conn.execute(
            f"""
            SELECT r.dish_id, ri.ingredient_name, ri.quantity_grams
            FROM recipe r
            JOIN recipe_ingredient ri ON ri.recipe_id = r.id
            WHERE r.dish_id IN ({placeholders})
            ORDER BY r.id
            """,
            list(remaining),
        ).fetchall()
        seen_dishes = set()
        current_recipe_per_dish = {}
        for row in fallback_rows:
            dish_id = row["dish_id"]
            if dish_id not in current_recipe_per_dish:
                current_recipe_per_dish[dish_id] = True
                seen_dishes.add(dish_id)
            if dish_id in seen_dishes:
                dishes[dish_id]["ingredients"].append({
                    "name": row["ingredient_name"],
                    "amount_g": row["quantity_grams"],
                })

    conn.close()

    # Index by lowercase dish name for matching
    by_name = {}
    for dish in dishes.values():
        if dish["ingredients"]:  # Only include dishes with ingredients
            by_name[dish["name"].lower()] = dish

    print(f"Loaded {len(by_name)} dishes with ingredients from KG")
    return by_name


def food101_to_dish_name(food101_label: str) -> str:
    """Convert Food-101 label (snake_case) to natural dish name."""
    return food101_label.replace("_", " ")


def find_kg_match(food101_label: str, kg_dishes: dict) -> dict | None:
    """Find a matching KG dish for a Food-101 category."""
    dish_name = food101_to_dish_name(food101_label)

    # Exact match
    if dish_name in kg_dishes:
        return kg_dishes[dish_name]

    # Substring match (one name fully contains the other)
    for kg_name, kg_dish in kg_dishes.items():
        if dish_name in kg_name or kg_name in dish_name:
            return kg_dish

    # Strict fuzzy match — threshold 0.8 to avoid false positives
    best_score = 0
    best_match = None
    for kg_name, kg_dish in kg_dishes.items():
        score = SequenceMatcher(None, dish_name, kg_name).ratio()
        if score > best_score and score >= 0.8:
            best_score = score
            best_match = kg_dish

    return best_match


def main():
    parser = argparse.ArgumentParser(description="Augment training data from KG")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kg-db", type=Path, default=_KG_DB_PATH)
    args = parser.parse_args()

    kg_dishes = load_kg_dishes(args.kg_db)
    if not kg_dishes:
        print("No KG data available, exiting")
        return

    manifest = json.loads(args.manifest.read_text())

    args.output.parent.mkdir(parents=True, exist_ok=True)

    matched = 0
    unmatched_categories = set()

    with open(args.output, "w") as out_f:
        for entry in manifest:
            food101_label = entry.get("food101_label", "")
            if not food101_label:
                continue

            kg_dish = find_kg_match(food101_label, kg_dishes)
            if kg_dish is None:
                unmatched_categories.add(food101_label)
                continue

            # Build target JSON in our format
            target = {
                "dishes": [{
                    "name": kg_dish["name"],
                    "ingredients": kg_dish["ingredients"],
                }]
            }

            out_entry = {
                "image_path": entry["image_path"],
                "food101_label": food101_label,
                "kg_label": target,
                "kg_dish_name": kg_dish["name"],
                "source": "knowledge_graph",
            }
            out_f.write(json.dumps(out_entry) + "\n")
            matched += 1

    print(f"\nKG augmentation: {matched} images matched to KG dishes")
    print(f"Unmatched categories: {len(unmatched_categories)}")
    if unmatched_categories:
        for cat in sorted(unmatched_categories)[:20]:
            print(f"  - {cat}")


if __name__ == "__main__":
    main()
