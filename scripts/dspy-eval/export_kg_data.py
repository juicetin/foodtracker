#!/usr/bin/env python3
"""
Export recipe priors and caloric density tables from the Knowledge Graph.

Produces two JSON files consumed by auto-strat-eval's postprocessor and metric:
  - data/recipe_priors.json   — typical ingredient weights per dish
  - data/caloric_density.json — kcal/g and macros per ingredient (USDA-backed)

Usage:
    python export_kg_data.py                              # default paths
    python export_kg_data.py --db /path/to/food-knowledge.db --out ./data
"""

import argparse
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


DB_PATH = Path(__file__).parent.parent.parent / "knowledge-graph" / "food-knowledge.db"
OUT_DIR = Path(__file__).parent / "data"


def export_recipe_priors(conn: sqlite3.Connection) -> dict:
    """
    For each dish, collect all recipe ingredients and compute statistics.

    Returns:
        {
            "fried rice": {
                "serving_g": 385,
                "ingredients": {
                    "rice": {"median_g": 200, "p10_g": 150, "p90_g": 250, "count": 3},
                    ...
                }
            },
            ...
        }
    """
    cursor = conn.cursor()

    # Get all dishes with canonical recipes
    cursor.execute("""
        SELECT
            d.canonical_name,
            d.default_serving_grams,
            ri.ingredient_name,
            ri.quantity_grams
        FROM dish d
        JOIN recipe r ON r.dish_id = d.id
        JOIN recipe_ingredient ri ON ri.recipe_id = r.id
        WHERE ri.quantity_grams > 0
        ORDER BY d.canonical_name, ri.quantity_grams DESC
    """)

    # Group by dish → ingredient → list of weights
    dish_data: dict[str, dict] = {}
    ing_weights: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for dish_name, serving_g, ing_name, qty_g in cursor:
        ing_name_lower = ing_name.lower().strip()
        ing_weights[dish_name][ing_name_lower].append(qty_g)
        if dish_name not in dish_data:
            dish_data[dish_name] = {"serving_g": serving_g or 0}

    result = {}
    for dish_name, ingredients in ing_weights.items():
        dish_entry = {
            "serving_g": dish_data[dish_name]["serving_g"],
            "ingredients": {},
        }
        for ing_name, weights in ingredients.items():
            weights_sorted = sorted(weights)
            n = len(weights_sorted)
            dish_entry["ingredients"][ing_name] = {
                "median_g": round(statistics.median(weights_sorted), 1),
                "min_g": round(weights_sorted[0], 1),
                "max_g": round(weights_sorted[-1], 1),
                "p10_g": round(weights_sorted[max(0, int(n * 0.1))], 1),
                "p90_g": round(weights_sorted[min(n - 1, int(n * 0.9))], 1),
                "count": n,
            }
        result[dish_name] = dish_entry

    return result


def export_caloric_density(conn: sqlite3.Connection) -> dict:
    """
    Export per-ingredient caloric density from USDA data.

    Returns:
        {
            "rice": {"kcal_per_g": 3.65, "protein_per_g": 0.07, "fat_per_g": 0.01, "carbs_per_g": 0.80},
            "chicken breast": {"kcal_per_g": 1.65, ...},
            ...
        }

    Also includes a mapping from recipe ingredient names to their USDA-backed density,
    covering all ingredients that appear in recipes.
    """
    cursor = conn.cursor()

    # 1. Get all USDA foods with nutrition data
    usda_density = {}
    cursor.execute("""
        SELECT description, calories_per_100g, protein_per_100g, fat_per_100g, carbs_per_100g
        FROM usda_food
        WHERE calories_per_100g IS NOT NULL
    """)
    for desc, cal, prot, fat, carbs in cursor:
        key = desc.lower().strip()
        usda_density[key] = {
            "kcal_per_g": round(cal / 100, 4),
            "protein_per_g": round((prot or 0) / 100, 4),
            "fat_per_g": round((fat or 0) / 100, 4),
            "carbs_per_g": round((carbs or 0) / 100, 4),
        }

    # 2. Map recipe ingredient names → USDA density via the FK link
    ingredient_density = {}
    cursor.execute("""
        SELECT DISTINCT
            ri.ingredient_name,
            uf.description,
            uf.calories_per_100g,
            uf.protein_per_100g,
            uf.fat_per_100g,
            uf.carbs_per_100g
        FROM recipe_ingredient ri
        JOIN usda_food uf ON uf.fdc_id = ri.usda_fdc_id
        WHERE uf.calories_per_100g IS NOT NULL
    """)
    for ing_name, usda_desc, cal, prot, fat, carbs in cursor:
        key = ing_name.lower().strip()
        ingredient_density[key] = {
            "kcal_per_g": round(cal / 100, 4),
            "protein_per_g": round((prot or 0) / 100, 4),
            "fat_per_g": round((fat or 0) / 100, 4),
            "carbs_per_g": round((carbs or 0) / 100, 4),
            "usda_match": usda_desc,
        }

    # Merge: ingredient names take priority (they're what VLM outputs),
    # then fall back to USDA descriptions for broader coverage
    merged = {}
    merged.update(usda_density)
    merged.update(ingredient_density)  # ingredient names override USDA descriptions

    return merged


def main():
    parser = argparse.ArgumentParser(description="Export KG data for auto-strat-eval")
    parser.add_argument("--db", default=str(DB_PATH), help="Path to food-knowledge.db")
    parser.add_argument("--out", default=str(OUT_DIR), help="Output directory")
    args = parser.parse_args()

    db_path = Path(args.db)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        return

    conn = sqlite3.connect(str(db_path))

    # Export recipe priors
    priors = export_recipe_priors(conn)
    priors_path = out_dir / "recipe_priors.json"
    priors_path.write_text(json.dumps(priors, indent=2, ensure_ascii=False))
    print(f"Recipe priors: {len(priors)} dishes → {priors_path}")

    # Export caloric density
    density = export_caloric_density(conn)
    density_path = out_dir / "caloric_density.json"
    density_path.write_text(json.dumps(density, indent=2, ensure_ascii=False))
    print(f"Caloric density: {len(density)} ingredients → {density_path}")

    # Print some stats
    high_cal = sorted(
        [(k, v["kcal_per_g"]) for k, v in density.items()],
        key=lambda x: -x[1],
    )[:10]
    print("\nTop 10 caloric density ingredients:")
    for name, kcal in high_cal:
        print(f"  {name}: {kcal:.2f} kcal/g")

    low_cal = sorted(
        [(k, v["kcal_per_g"]) for k, v in density.items() if v["kcal_per_g"] > 0],
        key=lambda x: x[1],
    )[:10]
    print("\nBottom 10 caloric density ingredients:")
    for name, kcal in low_cal:
        print(f"  {name}: {kcal:.4f} kcal/g")

    conn.close()


if __name__ == "__main__":
    main()
