#!/usr/bin/env python3
"""
Phase 5: Analyze comparison results — per-image, per-cuisine, failure modes.

Usage:
    python analyze_results.py
    python analyze_results.py --report results/comparison_report.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tabulate import tabulate


RESULTS_DIR = Path(__file__).parent / "results"
DATASET_DIR = Path(__file__).parents[1] / ".." / "scripts" / "dspy-eval" / "dataset"

# Cuisine mapping for analysis
CUISINE_MAP = {
    "fried-rice": "Asian", "ramen": "Asian", "sushi": "Asian", "pad-thai": "Asian",
    "pad-see-ew": "Asian", "green-curry": "Asian", "tom-yum": "Asian",
    "mango-sticky-rice": "Asian", "dim-sum": "Asian", "mapo-tofu": "Asian",
    "kung-pao-chicken": "Asian", "banh-mi": "Asian", "bibimbap": "Asian",
    "pho": "Asian", "spring-rolls": "Asian", "dumplings": "Asian",
    "pizza": "Western", "burger": "Western", "steak-sandwich": "Western",
    "pasta": "Western", "salad": "Western", "eggs": "Western",
    "fruit": "Other", "curry": "Indian", "chicken-tikka-masala": "Indian",
    "indian-thali": "Indian", "burrito-bowl": "Mexican", "tacos": "Mexican",
    "veggie-bowl": "Western",
}


def load_report(report_path: Path) -> dict:
    return json.loads(report_path.read_text())


def load_dataset_metadata() -> dict[str, dict]:
    """Load ground truth metadata for cuisine mapping."""
    meta = {}
    dataset_dir = DATASET_DIR.resolve()
    if dataset_dir.exists():
        for f in sorted(dataset_dir.glob("*.json")):
            data = json.loads(f.read_text())
            meta[f.stem] = {
                "cuisine": data.get("dishes", [{}])[0].get("cuisine", "Unknown"),
                "dishes": data.get("dishes", []),
                "num_dishes": len(data.get("dishes", [])),
                "num_ingredients": sum(
                    len(d.get("ingredients", [])) for d in data.get("dishes", [])
                ),
            }
    return meta


def per_image_analysis(report: dict) -> str:
    """Compare per-image scores across models."""
    per_image = report.get("per_image", {})
    model_names = list(per_image.keys())

    if len(model_names) < 2:
        return "Need at least 2 models for per-image comparison\n"

    lines = ["## Per-Image Analysis\n"]

    # Build per-image score lookup
    image_scores = defaultdict(dict)
    for model_name, results in per_image.items():
        for r in results:
            img_id = r.get("image_id", "?")
            image_scores[img_id][model_name] = r.get("composite", 0)

    # Find biggest improvements and regressions
    if len(model_names) >= 2:
        base_model = model_names[0]
        for compare_model in model_names[1:]:
            deltas = []
            for img_id, scores in image_scores.items():
                if base_model in scores and compare_model in scores:
                    delta = scores[compare_model] - scores[base_model]
                    deltas.append((img_id, delta, scores[base_model], scores[compare_model]))

            deltas.sort(key=lambda x: x[1], reverse=True)

            lines.append(f"### {compare_model} vs {base_model}\n")

            if deltas:
                # Top 5 improvements
                lines.append("**Top 5 Improvements:**\n")
                headers = ["Image", "Delta", base_model, compare_model]
                rows = [(d[0], f"+{d[1]:.3f}", f"{d[2]:.3f}", f"{d[3]:.3f}") for d in deltas[:5]]
                lines.append(tabulate(rows, headers=headers, tablefmt="pipe"))
                lines.append("")

                # Top 5 regressions
                lines.append("**Top 5 Regressions:**\n")
                rows = [(d[0], f"{d[1]:.3f}", f"{d[2]:.3f}", f"{d[3]:.3f}") for d in deltas[-5:]]
                lines.append(tabulate(rows, headers=headers, tablefmt="pipe"))
                lines.append("")

                # Overall stats
                improvements = sum(1 for d in deltas if d[1] > 0.01)
                regressions = sum(1 for d in deltas if d[1] < -0.01)
                unchanged = len(deltas) - improvements - regressions
                lines.append(f"Improved: {improvements}, Regressed: {regressions}, Unchanged: {unchanged}")
                lines.append("")

    return "\n".join(lines)


def per_cuisine_analysis(report: dict, dataset_meta: dict) -> str:
    """Group results by cuisine and compare."""
    per_image = report.get("per_image", {})
    model_names = list(per_image.keys())

    lines = ["## Per-Cuisine Analysis\n"]

    # Build cuisine groups
    cuisine_scores = defaultdict(lambda: defaultdict(list))

    for model_name, results in per_image.items():
        for r in results:
            img_id = r.get("image_id", "?")
            cuisine = CUISINE_MAP.get(img_id, "Other")
            if img_id in dataset_meta:
                cuisine = dataset_meta[img_id].get("cuisine", cuisine)
            cuisine_scores[cuisine][model_name].append(r.get("composite", 0))

    # Build table
    headers = ["Cuisine", "N"] + model_names
    rows = []
    for cuisine in sorted(cuisine_scores.keys()):
        row = [cuisine]
        n = max(len(v) for v in cuisine_scores[cuisine].values())
        row.append(str(n))
        for model in model_names:
            scores = cuisine_scores[cuisine].get(model, [])
            if scores:
                row.append(f"{np.mean(scores):.3f}")
            else:
                row.append("—")
        rows.append(row)

    lines.append(tabulate(rows, headers=headers, tablefmt="pipe"))
    lines.append("")
    return "\n".join(lines)


def failure_mode_analysis(report: dict) -> str:
    """Categorize failures across models."""
    per_image = report.get("per_image", {})
    lines = ["## Failure Mode Analysis\n"]

    for model_name, results in per_image.items():
        lines.append(f"### {model_name}\n")

        categories = defaultdict(int)
        for r in results:
            composite = r.get("composite", 0)
            parsed = r.get("json_parsed", False)

            if not parsed:
                categories["JSON parse failure"] += 1
            elif composite < 0.2:
                # Check which sub-metric failed most
                if r.get("dish_name_f1", 1) < 0.2:
                    categories["Wrong dish identification"] += 1
                elif r.get("ingredient_recall", 1) < 0.2:
                    categories["Missing most ingredients"] += 1
                elif r.get("weight_mae_score", 1) < 0.2:
                    categories["Wildly wrong weights"] += 1
                else:
                    categories["Multiple failures"] += 1
            elif composite < 0.4:
                if r.get("ingredient_recall", 1) < 0.4:
                    categories["Missing key ingredients"] += 1
                elif r.get("calorie_weighted_mae", 1) < 0.3:
                    categories["Poor weight accuracy (calorie-critical)"] += 1
                else:
                    categories["Moderate errors"] += 1
            elif composite < 0.6:
                categories["Acceptable (room for improvement)"] += 1
            else:
                categories["Good"] += 1

        rows = sorted(categories.items(), key=lambda x: -x[1])
        lines.append(tabulate(rows, headers=["Category", "Count"], tablefmt="pipe"))
        lines.append("")

    return "\n".join(lines)


def calorie_error_analysis(report: dict, dataset_meta: dict) -> str:
    """Compute real-world calorie errors per model."""
    per_image = report.get("per_image", {})
    lines = ["## Calorie Error Analysis (Real-World Impact)\n"]

    for model_name, results in per_image.items():
        total_cal_acc = [r.get("total_calorie_accuracy", 0) for r in results]
        if total_cal_acc:
            lines.append(f"### {model_name}")
            lines.append(f"  Mean total calorie accuracy: {np.mean(total_cal_acc):.3f}")
            lines.append(f"  Std: {np.std(total_cal_acc):.3f}")
            lines.append(f"  Min: {np.min(total_cal_acc):.3f}")
            lines.append(f"  Max: {np.max(total_cal_acc):.3f}")
            lines.append("")

    return "\n".join(lines)


def statistical_significance(report: dict) -> str:
    """Check if differences are statistically meaningful with 56 images."""
    per_image = report.get("per_image", {})
    model_names = list(per_image.keys())
    lines = ["## Statistical Notes\n"]

    lines.append(f"N = 56 images. With this sample size:")
    lines.append(f"  - Composite differences < 0.05 may not be meaningful")
    lines.append(f"  - Report 95% confidence intervals where possible")
    lines.append("")

    for model_name, results in per_image.items():
        composites = [r.get("composite", 0) for r in results]
        if composites:
            mean = np.mean(composites)
            std = np.std(composites)
            n = len(composites)
            ci95 = 1.96 * std / np.sqrt(n)
            lines.append(f"**{model_name}**: {mean:.3f} +/- {ci95:.3f} (95% CI)")

    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Analyze comparison results")
    parser.add_argument(
        "--report", type=Path,
        default=RESULTS_DIR / "comparison_report.json",
    )
    args = parser.parse_args()

    if not args.report.exists():
        print(f"ERROR: Report not found at {args.report}")
        print("Run compare.py first to generate results.")
        return

    report = load_report(args.report)
    dataset_meta = load_dataset_metadata()

    sections = [
        "# Gemma 3 4B Fine-Tuning Analysis Report\n",
        per_image_analysis(report),
        per_cuisine_analysis(report, dataset_meta),
        failure_mode_analysis(report),
        calorie_error_analysis(report, dataset_meta),
        statistical_significance(report),
    ]

    full_report = "\n".join(sections)

    # Print to console
    print(full_report)

    # Save
    output_path = RESULTS_DIR / "analysis_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(full_report)
    print(f"\nReport saved to {output_path}")


if __name__ == "__main__":
    main()
