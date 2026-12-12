#!/usr/bin/env python3
"""
Phase 4: Three-way comparison of Gemini Nano, base Gemma 3 4B, and fine-tuned Gemma 3 4B.

Runs all three models on the identical 56-image eval set with identical prompts,
metrics, and postprocessing. Produces a comparison table and JSON report.

Usage:
    # Run all three (Gemini Nano results must be pre-computed)
    python compare.py \
        --gemini-results ../results/gemini_nano_results.json \
        --adapter-path ~/media/foodtracker/checkpoints/gemma3-4b-food/final

    # Run only Gemma models (skip Gemini Nano)
    python compare.py --skip-gemini --adapter-path /path/to/adapter

    # Import existing Gemini Nano results from auto-strat-eval
    python compare.py --import-gemini-tsv ../../scripts/auto-strat-eval/strategy/results.tsv
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from tabulate import tabulate


EVAL_SCRIPT = Path(__file__).parent / "eval_gemma.py"
CONFIG_PATH = Path(__file__).parent / "configs" / "eval_config.yaml"
RESULTS_DIR = Path(__file__).parent / "results"


def run_gemma_eval(label: str, adapter_path: str | None = None,
                   quantization: str = "4bit", prompt_file: str = "v43-simple-names.json") -> dict:
    """Run eval_gemma.py and return results."""
    cmd = [
        sys.executable, str(EVAL_SCRIPT),
        "--config", str(CONFIG_PATH),
        "--quantization", quantization,
        "--prompt-file", prompt_file,
        "--label", label,
    ]
    if adapter_path:
        cmd += ["--adapter-path", adapter_path]

    print(f"\n{'='*60}")
    print(f"Running eval: {label}")
    print(f"{'='*60}")

    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"ERROR: eval failed for {label}")
        return {}

    # Load results from output file
    results_path = RESULTS_DIR / f"eval_{label}.json"
    if results_path.exists():
        return json.loads(results_path.read_text())
    return {}


def load_gemini_results(results_path: Path) -> dict:
    """Load pre-computed Gemini Nano results."""
    if not results_path.exists():
        print(f"WARN: Gemini results not found at {results_path}")
        return {}
    return json.loads(results_path.read_text())


def import_gemini_from_tsv(tsv_path: Path, prompt_version: str = "v43") -> dict:
    """Import Gemini Nano results from auto-strat-eval results.tsv."""
    if not tsv_path.exists():
        print(f"WARN: TSV not found at {tsv_path}")
        return {}

    # Parse TSV to find the best run matching our prompt
    best_row = None
    best_composite = -1

    with open(tsv_path) as f:
        header = f.readline().strip().split("\t")
        for line in f:
            cols = line.strip().split("\t")
            if len(cols) < len(header):
                continue
            row = dict(zip(header, cols))
            prompt = row.get("prompt", "")
            if prompt_version in prompt:
                try:
                    composite = float(row.get("composite", 0))
                    if composite > best_composite:
                        best_composite = composite
                        best_row = row
                except ValueError:
                    continue

    if best_row is None:
        print(f"No results found for prompt {prompt_version} in TSV")
        return {}

    # Convert to our summary format
    summary = {
        "model_id": "gemini-nano (chrome)",
        "adapter_path": None,
        "prompt_file": best_row.get("prompt", ""),
        "composite": float(best_row.get("composite", 0)),
        "parse_rate": float(best_row.get("parse_rate", 0)),
        "avg_latency": float(best_row.get("latency", 0)),
    }

    # Map available sub-metrics
    for key in ("recall", "precision", "weight_mae"):
        if key in best_row:
            summary[f"ingredient_{key}" if key != "weight_mae" else "weight_mae_score"] = float(best_row[key])

    return {"summary": summary, "per_image": [], "source": "auto-strat-eval TSV"}


def build_comparison_table(results: dict[str, dict]) -> str:
    """Build a formatted comparison table."""
    metrics = [
        ("Composite", "composite"),
        ("Dish Name F1", "dish_name_f1"),
        ("Ingredient Recall", "ingredient_recall"),
        ("Ingredient F2", "ingredient_f2"),
        ("Weight MAE Score", "weight_mae_score"),
        ("Cal-Weighted MAE", "calorie_weighted_mae"),
        ("Total Calorie Acc", "total_calorie_accuracy"),
        ("Halluc. Penalty", "weight_hallucination_penalty"),
        ("Parse Rate", "parse_rate"),
        ("Avg Latency/img", "avg_latency"),
    ]

    headers = ["Metric"] + list(results.keys())
    rows = []
    for display_name, key in metrics:
        row = [display_name]
        for model_name, model_data in results.items():
            summary = model_data.get("summary", {})
            val = summary.get(key, "—")
            if isinstance(val, float):
                if key == "avg_latency":
                    row.append(f"{val:.1f}s")
                else:
                    row.append(f"{val:.4f}")
            else:
                row.append(str(val))
        rows.append(row)

    return tabulate(rows, headers=headers, tablefmt="pipe")


def compute_deltas(results: dict[str, dict]) -> str:
    """Compute improvement deltas between models."""
    model_names = list(results.keys())
    if len(model_names) < 2:
        return ""

    lines = ["\n## Deltas\n"]
    baseline_name = model_names[0]
    baseline = results[baseline_name].get("summary", {})

    for other_name in model_names[1:]:
        other = results[other_name].get("summary", {})
        lines.append(f"### {other_name} vs {baseline_name}\n")
        for key in ("composite", "ingredient_recall", "calorie_weighted_mae", "total_calorie_accuracy"):
            b = baseline.get(key)
            o = other.get(key)
            if isinstance(b, (int, float)) and isinstance(o, (int, float)):
                delta = o - b
                direction = "+" if delta > 0 else ""
                lines.append(f"  {key}: {direction}{delta:.4f}")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Three-way model comparison")
    parser.add_argument("--adapter-path", type=str, default=None,
                        help="Path to fine-tuned LoRA adapter (e.g., ~/media/.../gemma3-4b-food/v1)")
    parser.add_argument("--gemini-results", type=Path, default=None,
                        help="Path to pre-computed Gemini Nano results JSON")
    parser.add_argument("--import-gemini-tsv", type=Path, default=None,
                        help="Import Gemini results from auto-strat-eval results.tsv")
    parser.add_argument("--skip-gemini", action="store_true",
                        help="Skip Gemini Nano comparison")
    parser.add_argument("--quantization", type=str, default="4bit")
    parser.add_argument("--prompt-file", type=str, default="v43-simple-names.json")
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of runs per model (for variance measurement)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}

    # 1. Gemini Nano results
    if not args.skip_gemini:
        if args.gemini_results:
            all_results["Gemini Nano"] = load_gemini_results(args.gemini_results)
        elif args.import_gemini_tsv:
            all_results["Gemini Nano"] = import_gemini_from_tsv(args.import_gemini_tsv)

    # 2. Base Gemma 3 4B
    print("\n" + "=" * 60)
    print("Evaluating: Gemma 3 4B (base)")
    print("=" * 60)
    base_results = run_gemma_eval(
        label="gemma3-4b-base",
        quantization=args.quantization,
        prompt_file=args.prompt_file,
    )
    if base_results:
        all_results["Gemma3 4B Base"] = base_results

    # 3. Fine-tuned Gemma 3 4B
    if args.adapter_path:
        print("\n" + "=" * 60)
        print("Evaluating: Gemma 3 4B (fine-tuned)")
        print("=" * 60)
        ft_results = run_gemma_eval(
            label="gemma3-4b-finetuned",
            adapter_path=args.adapter_path,
            quantization=args.quantization,
            prompt_file=args.prompt_file,
        )
        if ft_results:
            all_results["Gemma3 4B Fine-tuned"] = ft_results

    # Build comparison
    if not all_results:
        print("ERROR: No results to compare")
        sys.exit(1)

    table = build_comparison_table(all_results)
    deltas = compute_deltas(all_results)

    # Print
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)
    print(table)
    if deltas:
        print(deltas)

    # Save report
    report = {
        "models": {name: data.get("summary", {}) for name, data in all_results.items()},
        "per_image": {name: data.get("per_image", []) for name, data in all_results.items()},
    }

    report_json = RESULTS_DIR / "comparison_report.json"
    with open(report_json, "w") as f:
        json.dump(report, f, indent=2, default=str)

    report_md = RESULTS_DIR / "comparison_report.md"
    with open(report_md, "w") as f:
        f.write("# Gemma 3 4B vs Gemini Nano Comparison\n\n")
        f.write(table)
        f.write("\n")
        if deltas:
            f.write(deltas)
        f.write("\n")

    print(f"\nReports saved to:")
    print(f"  JSON: {report_json}")
    print(f"  Markdown: {report_md}")


if __name__ == "__main__":
    main()
