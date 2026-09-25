"""
Bridge: wires food-specific scoring functions into auto-strat-eval's MetricBuilder.

This file is referenced by project.yaml and loaded dynamically by the runner.
It must define:
  - parse_output(text: str) -> Any | None
  - score_detailed(prediction: Any, ground_truth: Any) -> dict
  - build_metric() -> MetricBuilder (optional, for programmatic use)

Metric version: S6 (calorie-weighted)
Changes from S5:
  - Added calorie_weighted_mae sub-metric (scales errors by kcal/g)
  - Added ingredient synonym table for better fuzzy matching
  - Rebalanced weights to emphasize calorie accuracy over uniform ingredient matching
"""

import json
import sys
from pathlib import Path

# Add auto-strat-eval to path for imports
_auto_strat_eval = Path(__file__).parent.parent / "auto-strat-eval"
if str(_auto_strat_eval) not in sys.path:
    sys.path.insert(0, str(_auto_strat_eval))

from eval.metric import (
    MetricBuilder,
    parse_json_output,
    normalize,
    to_number,
    fuzzy_match,
    best_match,
    fbeta_score,
)


# ---------------------------------------------------------------------------
# Caloric density data (loaded from exported KG data)
# ---------------------------------------------------------------------------

_DATA_DIR = Path(__file__).parent / "data"
_caloric_density: dict = {}

def _load_caloric_density():
    global _caloric_density
    density_path = _DATA_DIR / "caloric_density.json"
    if density_path.exists():
        _caloric_density = json.loads(density_path.read_text())

_load_caloric_density()


# Direct caloric density overrides for common ingredients
# These bypass the fuzzy search to avoid dry-vs-cooked and false-match issues.
# Values are for the COOKED/PREPARED form (what the model means when it says "rice 200g").
_CALORIC_OVERRIDES: dict[str, float] = {
    # Grains (cooked)
    "rice": 1.30, "white rice": 1.30, "cooked rice": 1.30, "steamed rice": 1.30,
    "brown rice": 1.12, "jasmine rice": 1.30, "basmati rice": 1.21,
    "cooked white rice": 1.30,
    # Noodles/pasta (cooked)
    "noodles": 1.38, "pasta": 1.31, "spaghetti": 1.31,
    "ramen noodles": 1.38, "udon noodles": 1.38, "soba noodles": 1.13,
    "rice noodles": 1.08, "egg noodles": 1.38,
    # Bread/baked
    "bread": 2.65, "toast": 2.65, "white bread": 2.67, "whole wheat bread": 2.47,
    "pita bread": 2.38, "naan": 2.62, "naan bread": 2.62, "tortilla": 2.37,
    "croissant": 4.06, "baguette": 2.74,
    # Proteins (cooked)
    "chicken": 1.97, "beef": 2.50, "pork": 1.98, "lamb": 2.94,
    "fish": 2.06, "fish fillet": 2.06, "shrimp": 0.99, "salmon": 2.08,
    "tofu": 0.76, "firm tofu": 0.76, "tempeh": 1.92,
    "egg": 1.54, "eggs": 1.54,
    "bacon": 5.41, "sausage": 3.01,
    # Dairy
    "butter": 7.17, "cream cheese": 3.42, "mozzarella": 2.80,
    "cheddar": 4.03, "parmesan": 4.20, "feta": 2.64,
    "yogurt": 0.63, "greek yogurt": 0.97, "milk": 0.61, "cream": 3.40,
    # Oils/fats
    "olive oil": 8.84, "vegetable oil": 8.84, "cooking oil": 8.84,
    "sesame oil": 8.84, "coconut oil": 8.62, "oil": 8.84,
    "ghee": 9.00,
    # Fruits
    "strawberries": 0.32, "strawberry": 0.32, "blueberries": 0.57,
    "banana": 0.89, "apple": 0.52, "mango": 0.60,
    "berries": 0.45, "mixed berries": 0.45,
    # Vegetables
    "tomato": 0.18, "tomatoes": 0.18, "grilled tomato": 0.18,
    "cherry tomatoes": 0.18, "onion": 0.40, "garlic": 1.49,
    "bell pepper": 0.26, "mushrooms": 0.22, "spinach": 0.23,
    "lettuce": 0.15, "cucumber": 0.15, "broccoli": 0.34,
    "potato": 0.77, "potatoes": 0.77, "sweet potato": 0.86,
    "corn": 0.86, "peas": 0.81, "carrot": 0.41, "cabbage": 0.25,
    "green onion": 0.32, "scallion": 0.32,
    # Legumes (cooked)
    "lentils": 1.16, "chickpeas": 1.64, "black beans": 1.32,
    "baked beans": 1.05, "kidney beans": 1.27,
    # Sauces/condiments
    "soy sauce": 0.53, "ketchup": 1.12, "mayo": 6.80, "mayonnaise": 6.80,
    "mustard": 0.60, "hot sauce": 0.11, "sriracha": 0.93,
    "tahini": 5.92, "hummus": 1.77,
    # Broth
    "broth": 0.04, "chicken broth": 0.04, "beef broth": 0.04,
    "pork broth": 0.04, "bone broth": 0.04,
    # Misc
    "sugar": 3.87, "honey": 3.04, "chocolate": 5.46,
    "coconut milk": 2.30, "cream cheese filling": 3.42,
    "flour": 3.64, "wheat flour": 3.64,
    "spices": 2.63, "salt": 0.0, "water": 0.0,
}


def _get_kcal_per_g(ingredient_name: str) -> float:
    """Look up caloric density for an ingredient. Returns default if not found."""
    name_n = normalize(ingredient_name)

    # Check overrides first (most common ingredients, avoids dry-vs-cooked issues)
    if name_n in _CALORIC_OVERRIDES:
        return _CALORIC_OVERRIDES[name_n]

    # Direct lookup
    if name_n in _caloric_density:
        return _caloric_density[name_n]["kcal_per_g"]

    # Try synonym resolution first
    resolved = _resolve_synonym(name_n)
    if resolved != name_n and resolved in _caloric_density:
        return _caloric_density[resolved]["kcal_per_g"]

    # Substring match: check if any key starts with or contains our name
    # (e.g., "toast" should match "toast, white bread" not "tomato")
    from difflib import SequenceMatcher
    best_score = 0.0
    best_kcal = None

    for key, data in _caloric_density.items():
        # Exact substring match (highest priority)
        if name_n in key or key in name_n:
            # Use token overlap to rank substring matches
            score = SequenceMatcher(None, name_n, key).ratio()
            if score > best_score:
                best_score = score
                best_kcal = data["kcal_per_g"]
            continue

        # Fuzzy lookup with HIGH threshold to avoid false matches
        # (0.55 was too low — "toast" matched "tomato" at 0.73)
        if abs(len(key) - len(name_n)) > 10:
            continue
        score = SequenceMatcher(None, name_n, key).ratio()
        if score > best_score and score >= 0.80:
            best_score = score
            best_kcal = data["kcal_per_g"]

    if best_kcal is not None:
        return best_kcal

    # Default: moderate caloric density (between veggie and protein)
    return 1.5


# ---------------------------------------------------------------------------
# Ingredient synonym table
# ---------------------------------------------------------------------------

# Maps VLM output names → canonical names for better fuzzy matching.
# These are common cases where string similarity fails but the ingredients
# are semantically equivalent for calorie tracking purposes.
INGREDIENT_SYNONYMS: dict[str, str] = {
    # Oils
    "cooking oil": "vegetable oil",
    "oil": "vegetable oil",
    "canola oil": "vegetable oil",
    "frying oil": "vegetable oil",
    # Rice
    "cooked white rice": "rice",
    "cooked rice": "rice",
    "steamed rice": "rice",
    "white rice": "rice",
    "jasmine rice": "rice",
    "basmati rice": "rice",
    # Proteins
    "chashu": "pork belly",
    "chashu pork": "pork belly",
    "char siu": "pork",
    "char siu pork": "pork",
    "ground meat": "ground beef",
    "minced meat": "ground beef",
    "chicken breast": "chicken",
    "chicken thigh": "chicken",
    "grilled chicken": "chicken",
    # Dairy
    "feta cheese": "feta",
    "mozzarella cheese": "mozzarella",
    "cheddar cheese": "cheddar",
    "parmesan cheese": "parmesan",
    "greek yogurt": "yogurt",
    # Noodles
    "wheat noodles": "noodles",
    "egg noodles": "noodles",
    "udon noodles": "noodles",
    "soba noodles": "noodles",
    "instant noodles": "ramen noodles",
    # Greens
    "mixed greens": "lettuce",
    "frisee lettuce": "lettuce",
    "romaine lettuce": "lettuce",
    "iceberg lettuce": "lettuce",
    "baby spinach": "spinach",
    # Broth
    "pork broth": "chicken broth",
    "beef broth": "chicken broth",
    "bone broth": "chicken broth",
    "dashi": "chicken broth",
    "miso broth": "miso paste",
    # Vegetables
    "spring onion": "green onion",
    "scallion": "green onion",
    "cherry tomatoes": "tomato",
    "grape tomatoes": "tomato",
    "roma tomato": "tomato",
    "red bell pepper": "bell pepper",
    "green bell pepper": "bell pepper",
    "yellow bell pepper": "bell pepper",
    "kalamata olives": "olives",
    "black olives": "olives",
    # Eggs
    "soft-boiled egg": "egg",
    "hard-boiled egg": "egg",
    "fried egg": "egg",
    "scrambled egg": "egg",
    # Seaweed
    "nori seaweed": "seaweed",
    "nori": "seaweed",
    "wakame": "seaweed",
    # Flour/baking
    "wheat flour": "flour",
    "all-purpose flour": "flour",
    "besan (gram flour)": "flour",
    "gram flour": "flour",
    # Prepared breads
    "pita": "pita bread",
    "naan": "naan bread",
    "flatbread": "naan bread",
    "chapati": "naan bread",
    "roti": "naan bread",
    # Spices (generic)
    "cumin powder": "cumin",
    "turmeric powder": "turmeric",
    "red chili powder": "chili powder",
    "chili flakes": "chili powder",
    # Ginger
    "ginger-garlic paste": "ginger",
    "ginger garlic paste": "ginger",
    "fresh ginger": "ginger",
    # Yogurt
    "plain yogurt": "yogurt",
    # Tofu
    "firm tofu": "tofu",
    "silken tofu": "tofu",
    "soft tofu": "tofu",
    # Fish
    "sea bass": "fish fillet",
    "salmon fillet": "fish fillet",
    "cod fillet": "fish fillet",
    "white fish": "fish fillet",
    "battered fish fillet": "fish fillet",
    "battered fish": "fish fillet",
    # Potato
    "chips": "french fries",
    "fries": "french fries",
    # Dumplings
    "dumpling wrappers": "wrapper dough",
    "wonton wrappers": "wrapper dough",
    "gyoza wrappers": "wrapper dough",
    # Berries
    "mixed berries": "berries",
    "blueberries": "berries",
    "strawberries": "berries",
    "raspberries": "berries",
}


def _resolve_synonym(name: str) -> str:
    """Resolve an ingredient name through the synonym table."""
    name_n = normalize(name)
    return INGREDIENT_SYNONYMS.get(name_n, name_n)


def _word_overlap_score(a: str, b: str) -> float:
    """Score based on shared words between two ingredient names.

    "battered fish fillet" vs "fish fillet" → 2 shared / 3 unique = 0.67
    "cooking oil" vs "vegetable oil" → 1 shared / 3 unique = 0.33
    """
    words_a = set(normalize(a).split())
    words_b = set(normalize(b).split())
    if not words_a or not words_b:
        return 0.0
    shared = words_a & words_b
    union = words_a | words_b
    return len(shared) / len(union) if union else 0.0


def _synonym_aware_fuzzy_match(a: str, b: str, threshold: float = 0.55) -> bool:
    """Fuzzy match with synonym resolution and word overlap."""
    a_resolved = _resolve_synonym(a)
    b_resolved = _resolve_synonym(b)

    # Try all combinations of character-level matching
    if fuzzy_match(a_resolved, b_resolved, threshold):
        return True
    if fuzzy_match(a_resolved, normalize(b), threshold):
        return True
    if fuzzy_match(normalize(a), b_resolved, threshold):
        return True
    if fuzzy_match(a, b, threshold):
        return True

    # Token-level matching (catches "battered fish fillet" vs "fish fillet")
    word_score = max(
        _word_overlap_score(a_resolved, b_resolved),
        _word_overlap_score(a, b),
    )
    return word_score >= 0.50


def _synonym_aware_best_match(name: str, candidates: list[str],
                               threshold: float = 0.5) -> str | None:
    """Find best match with synonym resolution and word overlap."""
    name_resolved = _resolve_synonym(name)

    best, best_score = None, 0.0
    for c in candidates:
        c_resolved = _resolve_synonym(c)
        # Score both resolved and original using character similarity, take best
        from difflib import SequenceMatcher
        score1 = SequenceMatcher(None, normalize(name_resolved), normalize(c_resolved)).ratio()
        score2 = SequenceMatcher(None, normalize(name), normalize(c)).ratio()
        # Also try word overlap (catches "battered fish fillet" ↔ "fish fillet")
        word1 = _word_overlap_score(name_resolved, c_resolved)
        word2 = _word_overlap_score(name, c)
        score = max(score1, score2, word1, word2)
        if score > best_score:
            best, best_score = c, score

    return best if best_score >= threshold else None


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

def parse_output(text: str):
    """Parse Gemini Nano's raw text into a list of dish dicts."""
    return parse_json_output(text, root_key="dishes")


# ---------------------------------------------------------------------------
# Food-specific sub-metrics
# ---------------------------------------------------------------------------

def dish_name_f1(pred_dishes, gt_dishes) -> float:
    """F1 score for dish name matching (fuzzy)."""
    if not gt_dishes:
        return 1.0 if not pred_dishes else 0.0
    if not pred_dishes:
        return 0.0

    pred_names = [d.get("name", "") for d in pred_dishes]
    gt_names = [d.get("name", "") for d in gt_dishes]

    matched_gt = set()
    tp = 0
    for pn in pred_names:
        for i, gn in enumerate(gt_names):
            if i not in matched_gt and fuzzy_match(pn, gn, threshold=0.5):
                tp += 1
                matched_gt.add(i)
                break

    precision = tp / len(pred_names) if pred_names else 0
    recall = tp / len(gt_names) if gt_names else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _flatten_ingredients(dishes, key="name"):
    """Extract normalized ingredient names or weights from a list of dishes."""
    items = []
    for d in (dishes or []):
        for ing in d.get("ingredients", []):
            if isinstance(ing, dict) and "name" in ing:
                items.append(ing)
            elif isinstance(ing, dict):
                # Dict without "name" key — skip
                continue
            elif isinstance(ing, str):
                items.append({"name": ing})
    return items


def ingredient_recall(pred_dishes, gt_dishes) -> float:
    """What fraction of ground truth ingredients were found? (synonym-aware)"""
    gt_ings = [normalize(i.get("name", "")) for i in _flatten_ingredients(gt_dishes)]
    if not gt_ings:
        return 1.0

    pred_ings = [normalize(i.get("name", "")) for i in _flatten_ingredients(pred_dishes)]

    found = 0
    used = set()
    for gt_name in gt_ings:
        for i, pred_name in enumerate(pred_ings):
            if i not in used and _synonym_aware_fuzzy_match(gt_name, pred_name, threshold=0.55):
                found += 1
                used.add(i)
                break

    return found / len(gt_ings)


def ingredient_precision(pred_dishes, gt_dishes) -> float:
    """What fraction of predicted ingredients are real? (synonym-aware)"""
    pred_ings = [normalize(i.get("name", "")) for i in _flatten_ingredients(pred_dishes)]
    if not pred_ings:
        return 1.0 if not gt_dishes else 0.0

    gt_ings = [normalize(i.get("name", "")) for i in _flatten_ingredients(gt_dishes)]
    if not gt_ings:
        return 0.0

    correct = 0
    used = set()
    for pred_name in pred_ings:
        for i, gt_name in enumerate(gt_ings):
            if i not in used and _synonym_aware_fuzzy_match(pred_name, gt_name, threshold=0.55):
                correct += 1
                used.add(i)
                break

    return correct / len(pred_ings)


def weight_mae_score(pred_dishes, gt_dishes) -> float:
    """Score based on mean absolute error of weight estimates (1.0 = perfect). Synonym-aware."""
    gt_weights = {}
    for ing in _flatten_ingredients(gt_dishes):
        if "amount_g" in ing:
            gt_weights[normalize(ing["name"])] = to_number(ing["amount_g"])

    if not gt_weights:
        return 1.0

    pred_weights = {}
    for ing in _flatten_ingredients(pred_dishes):
        if "amount_g" in ing:
            pred_weights[normalize(ing["name"])] = to_number(ing["amount_g"])

    if not pred_weights:
        return 0.0

    errors = []
    for gt_name, gt_g in gt_weights.items():
        match = _synonym_aware_best_match(gt_name, list(pred_weights.keys()))
        if match is not None:
            pred_g = pred_weights[match]
            rel_error = min(abs(pred_g - gt_g) / max(gt_g, 1), 1.0)
            errors.append(rel_error)
        else:
            errors.append(1.0)

    return max(0.0, 1.0 - sum(errors) / len(errors))


def calorie_weighted_mae(pred_dishes, gt_dishes) -> float:
    """
    Weight MAE scaled by caloric density (kcal/g).

    A 20% error on steak (2.5 kcal/g) contributes ~17x more to the score
    than a 20% error on lettuce (0.15 kcal/g). This directly measures
    the metric that matters: calorie tracking accuracy.

    Score: 1.0 = perfect, 0.0 = all weights wrong by maximum amount.
    """
    gt_weights = {}
    for ing in _flatten_ingredients(gt_dishes):
        if "amount_g" in ing:
            gt_weights[normalize(ing["name"])] = to_number(ing["amount_g"])

    if not gt_weights:
        return 1.0

    pred_weights = {}
    for ing in _flatten_ingredients(pred_dishes):
        if "amount_g" in ing:
            pred_weights[normalize(ing["name"])] = to_number(ing["amount_g"])

    if not pred_weights:
        return 0.0

    # Calculate calorie-weighted errors
    total_cal_error = 0.0
    total_cal_possible = 0.0

    for gt_name, gt_g in gt_weights.items():
        kcal_g = _get_kcal_per_g(gt_name)
        gt_cal = gt_g * kcal_g
        total_cal_possible += gt_cal

        match = _synonym_aware_best_match(gt_name, list(pred_weights.keys()))
        if match is not None:
            pred_g = pred_weights[match]
            pred_cal = pred_g * kcal_g
            cal_error = abs(pred_cal - gt_cal)
            total_cal_error += min(cal_error, gt_cal)  # Cap at 100% error
        else:
            total_cal_error += gt_cal  # Missing ingredient = 100% calorie error

    if total_cal_possible == 0:
        return 1.0

    return max(0.0, 1.0 - total_cal_error / total_cal_possible)


def total_calorie_accuracy(pred_dishes, gt_dishes) -> float:
    """
    Meal-level calorie accuracy — bypasses ingredient name matching entirely.

    Computes total calories for the entire predicted meal vs ground truth meal
    using the caloric density table. This measures what the user actually cares
    about: "how close is the total calorie estimate?"

    Robust to ingredient naming differences (chickpeas vs falafel balls) because
    it sums calories across ALL ingredients regardless of name matching.

    Score: 1.0 = perfect total calorie match, 0.0 = >100% error.
    """
    def _sum_calories(dishes):
        total = 0.0
        for ing in _flatten_ingredients(dishes):
            if "amount_g" in ing:
                name = ing.get("name", "")
                amount = to_number(ing["amount_g"])
                kcal_g = _get_kcal_per_g(name)
                total += amount * kcal_g
        return total

    gt_cal = _sum_calories(gt_dishes)
    if gt_cal <= 0:
        return 1.0

    pred_cal = _sum_calories(pred_dishes)
    if pred_cal <= 0:
        return 0.0

    rel_error = abs(pred_cal - gt_cal) / gt_cal
    return max(0.0, 1.0 - min(rel_error, 1.0))


def weight_hallucination_penalty(pred_dishes, gt_dishes) -> float:
    """Non-linear penalty for wildly wrong weights (>3x off → 0.6, >5x → 0.3). Synonym-aware."""
    gt_weights = {}
    for ing in _flatten_ingredients(gt_dishes):
        if "amount_g" in ing:
            gt_weights[normalize(ing["name"])] = to_number(ing["amount_g"])

    if not gt_weights:
        return 1.0

    pred_weights = {}
    for ing in _flatten_ingredients(pred_dishes):
        if "amount_g" in ing:
            pred_weights[normalize(ing["name"])] = to_number(ing["amount_g"])

    if not pred_weights:
        return 1.0

    worst_ratio = 1.0
    for gt_name, gt_g in gt_weights.items():
        if gt_g <= 0:
            continue
        match = _synonym_aware_best_match(gt_name, list(pred_weights.keys()))
        if match is not None:
            pred_g = pred_weights[match]
            if pred_g <= 0:
                worst_ratio = max(worst_ratio, 10.0)
                continue
            ratio = max(pred_g / gt_g, gt_g / pred_g)
            worst_ratio = max(worst_ratio, ratio)

    if worst_ratio > 5:
        return 0.3
    if worst_ratio > 3:
        return 0.6
    return 1.0


# ---------------------------------------------------------------------------
# Metric builder (S6: calorie-weighted)
# ---------------------------------------------------------------------------

def build_metric() -> MetricBuilder:
    """
    Compose the food identification metric using auto-strat-eval framework.

    S7 weights (meal-level calorie accuracy):
      - dish_name_f1:              0.05  (cosmetic — user can rename)
      - ingredient_recall:         0.10  (HITL: missing ingredients costly)
      - ingredient_f2:             0.20  (recall-weighted identification — reduced from 0.25)
      - weight_mae_score:          0.05  (uniform weight accuracy — reduced, superseded by calorie metrics)
      - calorie_weighted_mae:      0.20  (per-ingredient calorie accuracy — reduced from 0.25)
      - total_calorie_accuracy:    0.15  (NEW: meal-level calorie accuracy, no name matching needed)
      - weight_hallucination_penalty: 0.10 (extreme outlier detection)
      - parse_bonus:               0.15  (structured output reliability)
                                   ----
                                   1.00
    """
    return (
        MetricBuilder()
        .add("dish_name_f1", dish_name_f1, weight=0.05)
        .add("ingredient_recall", ingredient_recall, weight=0.10)
        .add_fbeta("ingredient_f2", ingredient_precision, ingredient_recall, beta=2, weight=0.20)
        .add("weight_mae_score", weight_mae_score, weight=0.05)
        .add("calorie_weighted_mae", calorie_weighted_mae, weight=0.20)
        .add("total_calorie_accuracy", total_calorie_accuracy, weight=0.15)
        .add("weight_hallucination_penalty", weight_hallucination_penalty, weight=0.10)
        .set_parse_bonus(0.15, fail_score=0.0)
    )


_metric = build_metric()


# ---------------------------------------------------------------------------
# Required interface for auto-strat-eval runner
# ---------------------------------------------------------------------------

def score_detailed(raw_output: str, ground_truth) -> dict:
    """Score a single prediction against ground truth. Called by runner.py."""
    pred_dishes = parse_output(raw_output)

    if pred_dishes is None:
        return {
            "composite": 0.0,
            "json_parsed": False,
            "dish_name_f1": 0.0,
            "ingredient_recall": 0.0,
            "ingredient_precision": 0.0,
            "ingredient_f2": 0.0,
            "weight_mae_score": 0.0,
            "calorie_weighted_mae": 0.0,
            "total_calorie_accuracy": 0.0,
            "weight_hallucination_penalty": 1.0,
            "pred_dishes": None,
            "raw_output": raw_output[:500],
        }

    # Normalize: ensure pred_dishes is a list of dicts with expected keys
    if isinstance(pred_dishes, list):
        normalized = []
        for d in pred_dishes:
            if isinstance(d, dict):
                normalized.append(d)
            elif isinstance(d, str):
                # Model returned a list of strings (dish names only)
                normalized.append({"name": d, "ingredients": []})
        pred_dishes = normalized
    elif isinstance(pred_dishes, dict):
        # Single dish returned as object
        pred_dishes = [pred_dishes]

    detail = _metric.score_detailed(pred_dishes, ground_truth)
    detail["json_parsed"] = True
    detail["pred_dishes"] = pred_dishes
    detail["raw_output"] = raw_output[:500]
    return detail
