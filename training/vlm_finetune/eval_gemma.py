#!/usr/bin/env python3
"""
Standalone eval runner for Gemma 3 4B (base or fine-tuned) on the food dataset.

Loads a HuggingFace VLM, runs it on the 56-image eval set, and scores
with the same S5/S6 metric used by the Gemini Nano pipeline.

Does NOT modify any existing eval infrastructure — imports metric and
postprocess modules read-only.

Usage:
    python eval_gemma.py                           # defaults from configs/eval_config.yaml
    python eval_gemma.py --config configs/eval_config.yaml
    python eval_gemma.py --adapter-path ./checkpoints/my-lora
    python eval_gemma.py --quantization none       # fp16 mode
    python eval_gemma.py --prompt-file v13-schema-first.json
"""

import argparse
import base64
import importlib.util
import json
import sys
import time
from pathlib import Path

import yaml
import numpy as np
from PIL import Image
from tabulate import tabulate


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    # Resolve relative paths from config dir
    config_dir = config_path.parent
    for section in ("dataset", ):
        for key in ("labels_dir", "image_root"):
            if section in cfg and key in cfg[section]:
                p = Path(cfg[section][key])
                if not p.is_absolute():
                    cfg[section][key] = str((config_dir / p).resolve())
    for key in ("metric_module", "postprocess_module"):
        if key in cfg:
            p = Path(cfg[key])
            if not p.is_absolute():
                cfg[key] = str((config_dir / p).resolve())
    if "prompts_dir" in cfg:
        p = Path(cfg["prompts_dir"])
        if not p.is_absolute():
            cfg["prompts_dir"] = str((config_dir / p).resolve())
    if "output_dir" in cfg:
        p = Path(cfg["output_dir"])
        if not p.is_absolute():
            cfg["output_dir"] = str((config_dir / p).resolve())
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_dataset(cfg: dict) -> list[dict]:
    labels_dir = Path(cfg["dataset"]["labels_dir"])
    image_root = Path(cfg["dataset"]["image_root"])
    image_key = cfg["dataset"].get("image_key", "image")
    gt_key = cfg["dataset"].get("ground_truth_key", "dishes")

    examples = []
    for json_file in sorted(labels_dir.glob("*.json")):
        data = json.loads(json_file.read_text())
        # Resolve image path relative to labels_dir
        img_rel = data[image_key]
        img_path = (labels_dir / img_rel).resolve()
        if not img_path.exists():
            # Try relative to image_root
            img_path = image_root / img_path.name
        if not img_path.exists():
            print(f"  WARN: image not found for {json_file.name}, skipping")
            continue
        examples.append({
            "id": json_file.stem,
            "image_path": img_path,
            "ground_truth": data[gt_key],
        })
    return examples


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def load_prompt(cfg: dict) -> str:
    prompts_dir = Path(cfg["prompts_dir"])
    prompt_file = cfg.get("prompt_file", "v43-simple-names.json")
    prompt_key = cfg.get("prompt_key", "food_prompt")
    prompt_path = prompts_dir / prompt_file
    data = json.loads(prompt_path.read_text())
    return data[prompt_key]


# ---------------------------------------------------------------------------
# Dynamic module loading (metric & postprocess)
# ---------------------------------------------------------------------------

def load_module(module_path: str, module_name: str):
    """Import a Python module from an arbitrary filesystem path."""
    path = Path(module_path).resolve()
    # Add parent directories to sys.path so the module's own imports work
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    # Also add auto-strat-eval for metric.py imports
    auto_strat = path.parent.parent / "auto-strat-eval"
    if auto_strat.exists() and str(auto_strat) not in sys.path:
        sys.path.insert(0, str(auto_strat))

    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(cfg: dict):
    """Load Gemma 3 4B vision model with optional LoRA adapter and quantization."""
    import torch
    from transformers import AutoProcessor, AutoModelForCausalLM

    model_cfg = cfg.get("model", {})
    model_id = model_cfg.get("model_id", "google/gemma-3-4b-it")
    adapter_path = model_cfg.get("adapter_path")
    quantization = model_cfg.get("quantization", "4bit")
    device = model_cfg.get("device", "auto")

    print(f"Loading model: {model_id}")
    print(f"  Quantization: {quantization}")
    print(f"  Adapter: {adapter_path or 'none (base model)'}")

    load_kwargs = {
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
    }

    if quantization == "4bit":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == "8bit":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16

    if device == "auto":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = device

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    if adapter_path:
        from peft import PeftModel
        print(f"  Loading LoRA adapter from {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    print(f"  Model loaded on {model.device}")
    return processor, model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(processor, model, image_path: Path, prompt_text: str, cfg: dict) -> str:
    """Run a single image through the model and return raw text output."""
    import torch

    model_cfg = cfg.get("model", {})
    max_new_tokens = model_cfg.get("max_new_tokens", 512)
    temperature = model_cfg.get("temperature", 0.2)

    image = Image.open(image_path).convert("RGB")

    # Build chat messages in the format Gemma 3 expects
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    # Use the processor's chat template
    input_text = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    inputs = processor(
        text=input_text,
        images=[image],
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
        )

    # Decode only the generated tokens (strip the prompt)
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    raw_output = processor.decode(generated_ids, skip_special_tokens=True)
    return raw_output.strip()


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------

def run_eval(cfg: dict, cli_args: argparse.Namespace) -> dict:
    # Apply CLI overrides
    if cli_args.adapter_path is not None:
        cfg.setdefault("model", {})["adapter_path"] = cli_args.adapter_path
    if cli_args.quantization is not None:
        cfg.setdefault("model", {})["quantization"] = cli_args.quantization
    if cli_args.prompt_file is not None:
        cfg["prompt_file"] = cli_args.prompt_file
    if cli_args.model_id is not None:
        cfg.setdefault("model", {})["model_id"] = cli_args.model_id

    # Load components
    dataset = load_dataset(cfg)
    prompt_text = load_prompt(cfg)
    metric_mod = load_module(cfg["metric_module"], "food_metric_bridge")
    postprocess_mod = None
    if cfg.get("postprocess_module"):
        postprocess_mod = load_module(cfg["postprocess_module"], "food_postprocess")

    print(f"\nDataset: {len(dataset)} images")
    print(f"Prompt: {cfg.get('prompt_file', 'unknown')}")
    print()

    # Load model
    processor, model = load_model(cfg)

    # Run eval
    results = []
    total_time = 0.0

    for i, example in enumerate(dataset):
        img_id = example["id"]
        print(f"  [{i+1}/{len(dataset)}] {img_id} ... ", end="", flush=True)

        t0 = time.time()
        raw_output = run_inference(processor, model, example["image_path"], prompt_text, cfg)
        latency = time.time() - t0
        total_time += latency

        # Optional postprocessing
        if postprocess_mod:
            parsed = metric_mod.parse_output(raw_output)
            if parsed is not None:
                prompt_metadata = json.loads(
                    Path(cfg["prompts_dir"], cfg.get("prompt_file", "")).read_text()
                )
                parsed = postprocess_mod.postprocess(parsed, prompt_metadata)
                # Re-serialize for scoring (score_detailed expects raw text)
                raw_output = json.dumps({"dishes": parsed})

        # Score
        detail = metric_mod.score_detailed(raw_output, example["ground_truth"])
        detail["image_id"] = img_id
        detail["latency"] = round(latency, 2)

        results.append(detail)
        status = "OK" if detail.get("json_parsed") else "PARSE_FAIL"
        print(f"{status}  composite={detail['composite']:.3f}  latency={latency:.1f}s")

    # Aggregate
    summary = aggregate_results(results)
    summary["total_images"] = len(dataset)
    summary["total_time"] = round(total_time, 1)
    summary["model_id"] = cfg.get("model", {}).get("model_id", "unknown")
    summary["adapter_path"] = cfg.get("model", {}).get("adapter_path")
    summary["prompt_file"] = cfg.get("prompt_file", "unknown")

    return {"summary": summary, "per_image": results}


def aggregate_results(results: list[dict]) -> dict:
    """Compute mean scores across all images."""
    if not results:
        return {}

    metric_keys = [
        "composite", "dish_name_f1", "ingredient_recall", "ingredient_precision",
        "ingredient_f2", "weight_mae_score", "calorie_weighted_mae",
        "total_calorie_accuracy", "weight_hallucination_penalty",
    ]

    summary = {}
    for key in metric_keys:
        values = [r[key] for r in results if key in r]
        if values:
            summary[key] = round(float(np.mean(values)), 4)
            summary[f"{key}_std"] = round(float(np.std(values)), 4)

    # Parse rate
    parsed = sum(1 for r in results if r.get("json_parsed"))
    summary["parse_rate"] = round(parsed / len(results), 4)

    # Latency
    latencies = [r["latency"] for r in results if "latency" in r]
    if latencies:
        summary["avg_latency"] = round(float(np.mean(latencies)), 2)

    return summary


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_summary(summary: dict):
    print("\n" + "=" * 60)
    print(f"MODEL: {summary.get('model_id', '?')}")
    print(f"ADAPTER: {summary.get('adapter_path') or 'none (base)'}")
    print(f"PROMPT: {summary.get('prompt_file', '?')}")
    print(f"IMAGES: {summary.get('total_images', '?')}")
    print(f"TOTAL TIME: {summary.get('total_time', '?')}s")
    print("=" * 60)

    rows = [
        ["Composite", summary.get("composite", "?")],
        ["Dish Name F1", summary.get("dish_name_f1", "?")],
        ["Ingredient Recall", summary.get("ingredient_recall", "?")],
        ["Ingredient F2", summary.get("ingredient_f2", "?")],
        ["Weight MAE Score", summary.get("weight_mae_score", "?")],
        ["Calorie-Weighted MAE", summary.get("calorie_weighted_mae", "?")],
        ["Total Calorie Acc", summary.get("total_calorie_accuracy", "?")],
        ["Halluc. Penalty", summary.get("weight_hallucination_penalty", "?")],
        ["Parse Rate", summary.get("parse_rate", "?")],
        ["Avg Latency/img", f"{summary.get('avg_latency', '?')}s"],
    ]
    print(tabulate(rows, headers=["Metric", "Score"], floatfmt=".4f"))
    print()


def save_results(report: dict, output_dir: str, label: str):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"eval_{label}.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Results saved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Eval Gemma 3 4B on food dataset")
    parser.add_argument(
        "--config", type=Path,
        default=Path(__file__).parent / "configs" / "eval_config.yaml",
        help="Path to eval config YAML",
    )
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--quantization", choices=["none", "4bit", "8bit"], default=None)
    parser.add_argument("--prompt-file", type=str, default=None)
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--label", type=str, default=None, help="Label for output file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = run_eval(cfg, args)

    print_summary(report["summary"])

    label = args.label or cfg.get("model", {}).get("model_id", "gemma").split("/")[-1]
    if args.adapter_path:
        label += "_finetuned"
    save_results(report, cfg.get("output_dir", "results"), label)


if __name__ == "__main__":
    main()
