#!/usr/bin/env python3
"""
Phase 3: QLoRA fine-tuning of Gemma 3 4B for food ingredient/weight estimation.

Fine-tunes the vision-language model using QLoRA on the prepared dataset.
Designed for AMD Radeon 7900 XT (20GB VRAM) with ROCm, with fallback options.

Usage:
    # QLoRA (default, requires bitsandbytes ROCm)
    python train_gemma3_qlora.py \
        --dataset-dir ~/media/foodtracker/datasets/gemma-finetune/final \
        --images-dir ~/media/foodtracker/datasets/gemma-finetune \
        --output-dir ~/media/foodtracker/checkpoints/gemma3-4b-food

    # LoRA fp16 fallback (no quantization, uses ~16GB VRAM)
    python train_gemma3_qlora.py --no-quantize ...

    # Dry run (check config, don't train)
    python train_gemma3_qlora.py --dry-run ...
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset
from PIL import Image


def check_environment():
    """Verify GPU and dependencies are available."""
    print("=" * 60)
    print("Environment Check")
    print("=" * 60)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"VRAM: {vram:.1f} GB")
    else:
        print("WARNING: No GPU detected, training will be very slow")

    try:
        import bitsandbytes
        print(f"bitsandbytes: {bitsandbytes.__version__}")
    except ImportError:
        print("bitsandbytes: NOT INSTALLED (QLoRA unavailable, use --no-quantize)")

    try:
        import peft
        print(f"peft: {peft.__version__}")
    except ImportError:
        print("ERROR: peft not installed")
        sys.exit(1)

    try:
        import trl
        print(f"trl: {trl.__version__}")
    except ImportError:
        print("ERROR: trl not installed")
        sys.exit(1)

    try:
        import transformers
        print(f"transformers: {transformers.__version__}")
    except ImportError:
        print("ERROR: transformers not installed")
        sys.exit(1)

    print("=" * 60)


def load_training_data(dataset_dir: Path, images_dir: Path, split: str = "train") -> Dataset:
    """Load JSONL dataset into HuggingFace Dataset with images."""
    jsonl_path = dataset_dir / f"{split}.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Dataset not found: {jsonl_path}")

    records = []
    with open(jsonl_path) as f:
        for line in f:
            entry = json.loads(line)
            img_path = images_dir / entry["image_path"]
            if img_path.exists():
                records.append({
                    "image_path": str(img_path),
                    "messages": entry["messages"],
                })

    print(f"Loaded {len(records)} {split} examples")

    # Convert to HF Dataset
    def gen():
        for r in records:
            try:
                img = Image.open(r["image_path"]).convert("RGB")
                yield {"image": img, "messages": r["messages"]}
            except Exception as e:
                print(f"  WARN: failed to load {r['image_path']}: {e}")

    ds = Dataset.from_generator(gen)
    return ds


def create_model_and_processor(args):
    """Load Gemma 3 4B with QLoRA or LoRA config."""
    from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model_id = args.model_id

    # Processor
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

    # Quantization config
    # Use SDPA (Scaled Dot-Product Attention) — PyTorch's built-in flash-like
    # attention backend. Available on ROCm 7.x without the flash_attn package.
    load_kwargs = {
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
    }

    if not args.no_quantize:
        print("Using QLoRA (4-bit quantization)")
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        print("Using LoRA (fp16, no quantization)")
        load_kwargs["torch_dtype"] = torch.bfloat16

    load_kwargs["device_map"] = "auto"

    print(f"Loading {model_id}...")
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    if not args.no_quantize:
        model = prepare_model_for_kbit_training(model)

    # LoRA config
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "v_proj", "k_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return processor, model


def create_collator(processor):
    """Create a data collator that handles multimodal inputs."""

    def collate_fn(examples):
        # Each example has 'image' (PIL) and 'messages' (conversation list)
        texts = []
        images = []

        for ex in examples:
            img = ex["image"]
            msgs = ex["messages"]

            # Apply chat template
            text = processor.apply_chat_template(
                msgs, add_generation_prompt=False, tokenize=False
            )
            texts.append(text)
            images.append(img)

        # Tokenize with images
        batch = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        )

        # For causal LM, labels = input_ids (shifted internally)
        batch["labels"] = batch["input_ids"].clone()

        # Mask padding tokens in labels
        if processor.tokenizer.pad_token_id is not None:
            batch["labels"][batch["labels"] == processor.tokenizer.pad_token_id] = -100

        return batch

    return collate_fn


def train(args):
    from transformers import TrainingArguments, Trainer

    processor, model = create_model_and_processor(args)

    # Load datasets
    train_ds = load_training_data(args.dataset_dir, args.images_dir, "train")
    val_ds = load_training_data(args.dataset_dir, args.images_dir, "val")

    collator = create_collator(processor)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        bf16=True,
        gradient_checkpointing=True,  # Trade compute for VRAM — critical for vision
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        report_to="wandb" if args.wandb else "none",
        run_name=f"gemma3-4b-food-{'qlora' if not args.no_quantize else 'lora'}",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    print(f"\nStarting training:")
    print(f"  Train examples: {len(train_ds)}")
    print(f"  Val examples: {len(val_ds)}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Effective batch size: {args.batch_size * args.grad_accum}")
    print(f"  LR: {args.lr}")
    print(f"  Output: {output_dir}")

    if args.dry_run:
        print("\n[DRY RUN] Skipping training")
        return

    trainer.train()

    # Save final adapter with versioned metadata for OTA delivery
    adapter_version = args.adapter_version
    final_dir = output_dir / adapter_version
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    print(f"\nAdapter saved to {final_dir}")

    # Compute adapter size
    adapter_size_bytes = sum(
        f.stat().st_size for f in final_dir.rglob("*") if f.is_file()
    )

    # Adapter manifest — designed for future OTA delivery
    # Base model ships once (~2.5GB), adapters update independently (~60MB)
    adapter_manifest = {
        "adapter_version": adapter_version,
        "adapter_type": args.adapter_type,
        "base_model_id": args.model_id,
        "lora_rank": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "supported_ranks": [args.lora_r],
        "adapter_size_bytes": adapter_size_bytes,
        "adapter_size_mb": round(adapter_size_bytes / 1e6, 1),
        "training": {
            "quantization": "4bit" if not args.no_quantize else "none",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "train_examples": len(train_ds),
            "val_examples": len(val_ds),
        },
        "deployment": {
            "format": "peft_safetensors",
            "compatible_runtimes": ["transformers+peft", "mediapipe_llm_inference"],
            "notes": (
                "For MediaPipe/LiteRT deployment: convert base model to .tflite, "
                "then use LlmInferenceOptions.setLoraPath() with this adapter. "
                "See: https://ai.google.dev/edge/mediapipe/solutions/genai/llm_inference"
            ),
        },
    }
    with open(final_dir / "adapter_manifest.json", "w") as f:
        json.dump(adapter_manifest, f, indent=2)

    # Also save at output root for easy discovery
    with open(output_dir / "training_config.json", "w") as f:
        json.dump(adapter_manifest, f, indent=2)

    print(f"Adapter size: {adapter_manifest['adapter_size_mb']} MB")
    print(f"Manifest: {final_dir / 'adapter_manifest.json'}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 3 4B for food estimation")

    # Data
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="Directory with train.jsonl and val.jsonl")
    parser.add_argument("--images-dir", type=Path, required=True,
                        help="Root directory containing images/ subfolder")

    # Model
    parser.add_argument("--model-id", type=str, default="google/gemma-3-4b-it")
    parser.add_argument("--no-quantize", action="store_true",
                        help="Use fp16 LoRA instead of QLoRA (fallback for ROCm issues)")

    # LoRA rank selection (intrinsic dimensionality of the knowledge gap):
    #   r=16  — single ingredients (apple, banana). ~30MB adapter.
    #   r=32  — simple plated meals. ~60MB adapter.
    #   r=64  — complex plates: mixed bowls, stacked items, sauces, occlusion. ~120MB adapter.
    #   r=128 — 3D volumetrics / depth estimation (overkill for our task).
    # Our eval's worst cases (dim sum, thali, korean BBQ) are high-entropy
    # multi-dish scenes with occlusion, so we default to r=64.
    # alpha = 2x rank is the standard scaling convention.
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)

    # Training — with r=64 QLoRA on 20GB VRAM we have ~10GB headroom,
    # so we can use batch_size=2 with grad_accum=4 (effective batch=8,
    # fewer accumulation steps = faster training)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=500)

    # Output
    parser.add_argument("--output-dir", type=Path,
                        default=Path.home() / "media" / "foodtracker" / "checkpoints" / "gemma3-4b-food")

    # Adapter versioning — each training run produces a versioned adapter
    # that can be delivered independently of the base model via OTA
    parser.add_argument("--adapter-version", type=str, default="v1",
                        help="Adapter version tag (e.g., v1, v2). Creates output-dir/<version>/")
    parser.add_argument("--adapter-type", type=str, default="food_general",
                        help="Adapter specialization (e.g., food_general, cuisine_asian, calorie_specialist)")

    # Misc
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    check_environment()
    train(args)


if __name__ == "__main__":
    main()
