#!/usr/bin/env python3
"""
Export a trained LoRA adapter for deployment.

Supports two export modes:
1. Merged — merge LoRA weights into base model, then quantize (for eval/server)
2. Standalone — package just the adapter files for OTA delivery (for mobile hot-swap)

The standalone export produces a minimal bundle suitable for delivery via
MediaPipe's LlmInferenceOptions.setLoraPath() on Android, or via PEFT
loading on server-side.

Usage:
    # Standalone adapter bundle (for OTA delivery)
    python export_adapter.py standalone \
        --adapter-path ~/media/foodtracker/checkpoints/gemma3-4b-food/v1 \
        --output ~/media/foodtracker/adapters/food_general_v1.zip

    # Merged model (for eval or server deployment)
    python export_adapter.py merged \
        --adapter-path ~/media/foodtracker/checkpoints/gemma3-4b-food/v1 \
        --output-dir ~/media/foodtracker/models/gemma3-4b-food-merged

    # List adapter versions
    python export_adapter.py list \
        --checkpoints-dir ~/media/foodtracker/checkpoints/gemma3-4b-food
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path


def cmd_standalone(args):
    """Package adapter files into a minimal OTA-ready bundle."""
    adapter_path = Path(args.adapter_path)
    manifest_path = adapter_path / "adapter_manifest.json"

    if not adapter_path.exists():
        print(f"ERROR: Adapter not found at {adapter_path}")
        return

    # Identify adapter weight files
    adapter_files = []
    for pattern in ("*.safetensors", "*.bin", "adapter_config.json", "adapter_manifest.json"):
        adapter_files.extend(adapter_path.glob(pattern))

    if not adapter_files:
        print(f"ERROR: No adapter files found in {adapter_path}")
        return

    total_size = sum(f.stat().st_size for f in adapter_files)
    print(f"Adapter files: {len(adapter_files)}")
    print(f"Total size: {total_size / 1e6:.1f} MB")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if output.suffix == ".zip":
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in adapter_files:
                zf.write(f, f.name)
        compressed_size = output.stat().st_size
        print(f"Bundle: {output} ({compressed_size / 1e6:.1f} MB compressed)")
    else:
        # Copy to directory
        output.mkdir(parents=True, exist_ok=True)
        for f in adapter_files:
            shutil.copy2(f, output / f.name)
        print(f"Bundle: {output}")

    # Print OTA delivery info
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        print(f"\nAdapter Info:")
        print(f"  Version: {manifest.get('adapter_version', '?')}")
        print(f"  Type: {manifest.get('adapter_type', '?')}")
        print(f"  Rank: {manifest.get('lora_rank', '?')}")
        print(f"  Base model: {manifest.get('base_model_id', '?')}")
        print(f"\nAndroid deployment:")
        print(f"  LlmInferenceOptions.builder()")
        print(f'    .setModelPath("base_gemma3_4b.tflite")')
        print(f'    .setLoraPath("{output.name}")')
        print(f"    .setSupportedLoraRanks(listOf({manifest.get('lora_rank', 32)}))")
        print(f"    .build()")


def cmd_merged(args):
    """Merge LoRA weights into base model for direct inference."""
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    from peft import PeftModel

    adapter_path = Path(args.adapter_path)
    manifest_path = adapter_path / "adapter_manifest.json"

    # Load manifest to get base model ID
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        model_id = manifest.get("base_model_id", "google/gemma-3-4b-it")
    else:
        model_id = "google/gemma-3-4b-it"

    print(f"Loading base model: {model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",  # Merge on CPU to avoid VRAM issues
        trust_remote_code=True,
    )

    print(f"Loading adapter: {adapter_path}")
    model = PeftModel.from_pretrained(model, str(adapter_path))

    print("Merging weights...")
    model = model.merge_and_unload()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving merged model to {output_dir}")
    model.save_pretrained(str(output_dir))

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    processor.save_pretrained(str(output_dir))

    total_size = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
    print(f"Merged model size: {total_size / 1e9:.1f} GB")


def cmd_list(args):
    """List all adapter versions in a checkpoints directory."""
    checkpoints_dir = Path(args.checkpoints_dir)

    if not checkpoints_dir.exists():
        print(f"No checkpoints at {checkpoints_dir}")
        return

    adapters = []
    for d in sorted(checkpoints_dir.iterdir()):
        manifest_path = d / "adapter_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            adapters.append(manifest)

    if not adapters:
        print("No versioned adapters found")
        return

    print(f"{'Version':<10} {'Type':<20} {'Rank':<6} {'Size (MB)':<10} {'Train Ex.':<10}")
    print("-" * 60)
    for a in adapters:
        print(
            f"{a.get('adapter_version', '?'):<10} "
            f"{a.get('adapter_type', '?'):<20} "
            f"{a.get('lora_rank', '?'):<6} "
            f"{a.get('adapter_size_mb', '?'):<10} "
            f"{a.get('training', {}).get('train_examples', '?'):<10}"
        )


def main():
    parser = argparse.ArgumentParser(description="Export LoRA adapter for deployment")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Standalone
    sp = subparsers.add_parser("standalone", help="Package adapter for OTA delivery")
    sp.add_argument("--adapter-path", type=str, required=True)
    sp.add_argument("--output", type=str, required=True,
                    help="Output path (.zip for compressed, directory otherwise)")

    # Merged
    sp = subparsers.add_parser("merged", help="Merge LoRA into base model")
    sp.add_argument("--adapter-path", type=str, required=True)
    sp.add_argument("--output-dir", type=str, required=True)

    # List
    sp = subparsers.add_parser("list", help="List adapter versions")
    sp.add_argument("--checkpoints-dir", type=str,
                    default=str(Path.home() / "media" / "foodtracker" / "checkpoints" / "gemma3-4b-food"))

    args = parser.parse_args()

    if args.command == "standalone":
        cmd_standalone(args)
    elif args.command == "merged":
        cmd_merged(args)
    elif args.command == "list":
        cmd_list(args)


if __name__ == "__main__":
    main()
