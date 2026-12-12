"""
Post-processing pipeline for VLM food identification output.

Transforms raw VLM dish/ingredient predictions before scoring, using:
  - Recipe priors: clamp weights to typical ranges for identified dishes
  - Caloric density: flag calorically implausible weights

Called by auto-strat-eval runner between JSON parsing and metric scoring.
The agent can evolve these functions independently of the metric.

Required interface:
    postprocess(dishes: list[dict], metadata: dict) -> list[dict]
"""

import json
from pathlib import Path
from difflib import SequenceMatcher

# ---------------------------------------------------------------------------
# Static data loading (loaded once at import time)
# ---------------------------------------------------------------------------

_DATA_DIR = Path(__file__).parent / "data"

_recipe_priors: dict = {}
_caloric_density: dict = {}

def _load_data():
    global _recipe_priors, _caloric_density
    priors_path = _DATA_DIR / "recipe_priors.json"
    density_path = _DATA_DIR / "caloric_density.json"

    if priors_path.exists():
        _recipe_priors = json.loads(priors_path.read_text())

    if density_path.exists():
        _caloric_density = json.loads(density_path.read_text())

_load_data()


# ---------------------------------------------------------------------------
# Fuzzy matching helpers
# ---------------------------------------------------------------------------

def _normalize(s: str) -> str:
    return s.lower().strip()


def _fuzzy_score(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalize(a), _normalize(b)).ratio()


def _best_dish_match(dish_name: str, threshold: float = 0.5) -> dict | None:
    """Find the best matching dish in recipe priors."""
    name_n = _normalize(dish_name)
    best_score = 0.0
    best_match = None

    for prior_name in _recipe_priors:
        score = _fuzzy_score(name_n, prior_name)
        if score > best_score:
            best_score = score
            best_match = prior_name

    if best_score >= threshold and best_match:
        return _recipe_priors[best_match]
    return None


def _best_ingredient_density(ing_name: str, threshold: float = 0.45) -> dict | None:
    """Find the best matching ingredient in caloric density table."""
    name_n = _normalize(ing_name)

    # Direct match first
    if name_n in _caloric_density:
        return _caloric_density[name_n]

    # Fuzzy search (only over recipe ingredient names, not all 8K USDA entries)
    best_score = 0.0
    best_match = None
    for density_name in _caloric_density:
        score = _fuzzy_score(name_n, density_name)
        if score > best_score:
            best_score = score
            best_match = density_name

    if best_score >= threshold and best_match:
        return _caloric_density[best_match]
    return None


# ---------------------------------------------------------------------------
# Weight clamping using recipe priors
# ---------------------------------------------------------------------------

# How far outside the prior range we allow (multiplicative)
CLAMP_TOLERANCE = 2.0


def clamp_weights_to_priors(dishes: list[dict]) -> list[dict]:
    """
    For each dish, if we have a recipe prior, clamp ingredient weights
    to within CLAMP_TOLERANCE × the prior's min/max range.

    Ingredients not found in the prior are left unchanged.
    """
    if not _recipe_priors:
        return dishes

    for dish in dishes:
        dish_name = dish.get("name", "")
        prior = _best_dish_match(dish_name)
        if not prior:
            continue

        prior_ings = prior.get("ingredients", {})
        for ing in dish.get("ingredients", []):
            if isinstance(ing, str):
                continue  # Skip string-only ingredients
            ing_name = _normalize(ing.get("name", ""))
            amount = ing.get("amount_g", 0)
            if not isinstance(amount, (int, float)):
                continue  # Skip malformed amounts (e.g., lists)
            if not ing_name or not amount:
                continue

            # Find matching prior ingredient
            best_prior = None
            best_score = 0.0
            for prior_ing_name, prior_stats in prior_ings.items():
                score = _fuzzy_score(ing_name, prior_ing_name)
                if score > best_score:
                    best_score = score
                    best_prior = prior_stats

            if best_prior and best_score >= 0.45:
                low = best_prior["min_g"] / CLAMP_TOLERANCE
                high = best_prior["max_g"] * CLAMP_TOLERANCE
                if amount < low:
                    ing["amount_g"] = round(low, 1)
                    ing["_clamped"] = "up"
                elif amount > high:
                    ing["amount_g"] = round(high, 1)
                    ing["_clamped"] = "down"

    return dishes


# ---------------------------------------------------------------------------
# Caloric plausibility check
# ---------------------------------------------------------------------------

# Maximum plausible calories for a single ingredient in one serving
MAX_SINGLE_INGREDIENT_KCAL = 2000


def flag_caloric_outliers(dishes: list[dict]) -> list[dict]:
    """
    Flag (but don't remove) ingredients whose calorie contribution
    seems implausible given their weight and caloric density.
    """
    if not _caloric_density:
        return dishes

    for dish in dishes:
        for ing in dish.get("ingredients", []):
            if isinstance(ing, str):
                continue  # Skip string-only ingredients
            name = ing.get("name", "")
            amount = ing.get("amount_g", 0)
            if not isinstance(amount, (int, float)):
                continue  # Skip malformed amounts
            if not name or not amount:
                continue

            density = _best_ingredient_density(name)
            if density:
                estimated_kcal = amount * density["kcal_per_g"]
                if estimated_kcal > MAX_SINGLE_INGREDIENT_KCAL:
                    # Scale down to max plausible
                    max_g = MAX_SINGLE_INGREDIENT_KCAL / density["kcal_per_g"]
                    ing["amount_g"] = round(max_g, 1)
                    ing["_calorie_clamped"] = True

    return dishes


# ---------------------------------------------------------------------------
# Public interface (called by runner.py)
# ---------------------------------------------------------------------------

def postprocess(dishes: list[dict], metadata: dict) -> list[dict]:
    """
    Main postprocess entry point.

    Args:
        dishes: List of dish dicts from VLM output (parsed JSON)
        metadata: Prompt metadata dict (version, name, etc.)

    Returns:
        Transformed list of dish dicts
    """
    # Check if postprocessing is disabled for this prompt
    if metadata.get("skip_postprocess"):
        return dishes

    dishes = clamp_weights_to_priors(dishes)
    dishes = flag_caloric_outliers(dishes)

    return dishes
