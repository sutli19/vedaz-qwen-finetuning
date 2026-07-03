"""
train.py
========
QLoRA fine-tuning of Qwen2.5 / Qwen3 on the Vedaz Vedic-astrology dataset,
using TRL's SFTTrainer + PEFT LoRA + bitsandbytes 4-bit quantization.

Supports:
    Qwen/Qwen2.5-3B-Instruct
    Qwen/Qwen2.5-7B-Instruct
    Qwen/Qwen3-4B
    Qwen/Qwen3-8B

All hyperparameters are read from config.yaml (per-model section) and can
be overridden on the command line. See config.yaml for the reasoning
behind each default.

USAGE
-----
    python train.py --model_key qwen2.5-7b --config config.yaml

    # override anything from config.yaml on the fly:
    python train.py --model_key qwen2.5-7b --config config.yaml \
        --learning_rate 1e-4 --num_train_epochs 4
"""

import argparse
import os

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model_key", required=True,
                     choices=["qwen2.5-3b", "qwen2.5-7b", "qwen3-4b", "qwen3-8b"])
    ap.add_argument("--train_file", default="data/processed/train.jsonl")
    ap.add_argument("--val_file", default="data/processed/val.jsonl")
    ap.add_argument("--output_dir", default=None)

    # Optional CLI overrides of config.yaml values
    ap.add_argument("--learning_rate", type=float, default=None)
    ap.add_argument("--num_train_epochs", type=float, default=None)
    ap.add_argument("--per_device_train_batch_size", type=int, default=None)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=None)
    ap.add_argument("--lora_r", type=int, default=None)
    ap.add_argument("--max_seq_length", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def load_config(path, model_key):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg["models"][model_key]
    shared_cfg = cfg["shared"]
    merged = {**shared_cfg, **model_cfg}
    return merged


def apply_overrides(cfg, args):
    for key in ("learning_rate", "num_train_epochs", "per_device_train_batch_size",
                "gradient_accumulation_steps", "lora_r", "max_seq_length"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    return cfg


def build_model_and_tokenizer(cfg):
    model_id = cfg["model_id"]
    is_qwen3 = "qwen3" in model_id.lower()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    attn_impl = "sdpa"
    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
        print("[INFO] flash-attn detected -> using flash_attention_2")
    except ImportError:
        print("[INFO] flash-attn not installed -> using sdpa attention "
              "(install `flash-attn` for a speed/memory boost on Ampere+ GPUs)")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # required for causal-LM SFT (not "left")

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    model.config.use_cache = False  # required alongside gradient checkpointing

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        # Target all linear projection layers (attention + MLP) -- standard
        # QLoRA recipe (Dettmers et al.) for maximum adaptation capacity at
        # a given rank; naming is identical across Qwen2.5 and Qwen3.
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer, is_qwen3


def formatting_func_factory(tokenizer, is_qwen3):
    """Builds a function that converts a dataset row into the final training
    string. Prefers the pre-rendered 'text' field written by
    prepare_dataset.py (rendered with the correct tokenizer/model already);
    falls back to rendering 'messages' live if 'text' is absent, so this
    script also works on datasets prepared without running prepare_dataset.py
    first."""

    def _format(example):
        if example.get("text"):
            return example["text"]
        kwargs = dict(tokenize=False, add_generation_prompt=False)
        if is_qwen3:
            kwargs["enable_thinking"] = False
        return tokenizer.apply_chat_template(example["messages"], **kwargs)

    return _format


def main():
    args = parse_args()
    cfg = load_config(args.config, args.model_key)
    cfg = apply_overrides(cfg, args)

    output_dir = args.output_dir or cfg.get("output_dir", f"outputs/{args.model_key}")
    os.makedirs(output_dir, exist_ok=True)

    print(f"=== Training {cfg['model_id']} ===")
    print(f"Config: {cfg}")

    model, tokenizer, is_qwen3 = build_model_and_tokenizer(cfg)

    train_ds = load_dataset("json", data_files=args.train_file, split="train")
    eval_ds = None
    if os.path.exists(args.val_file):
        eval_ds = load_dataset("json", data_files=args.val_file, split="train")

    formatting_func = formatting_func_factory(tokenizer, is_qwen3)

    sft_config = SFTConfig(
        output_dir=output_dir,
        max_seq_length=cfg["max_seq_length"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_ratio=cfg["warmup_ratio"],
        optim="paged_adamw_8bit",
        bf16=True,
        logging_steps=5,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=cfg.get("eval_steps", 10) if eval_ds is not None else None,
        save_strategy="steps",
        save_steps=cfg.get("save_steps", 20),
        save_total_limit=2,
        load_best_model_at_end=eval_ds is not None,
        metric_for_best_model="eval_loss" if eval_ds is not None else None,
        report_to=cfg.get("report_to", "none"),
        seed=args.seed,
        packing=False,  # keep conversations un-packed: preserves clean
                         # per-turn loss masking, important for a small,
                         # safety-sensitive dataset where every example matters
        dataset_text_field="text",
        max_grad_norm=cfg.get("max_grad_norm", 0.3),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        formatting_func=formatting_func,
        processing_class=tokenizer,
    )

    trainer.train()

    final_dir = os.path.join(output_dir, "final_adapter")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\nDone. LoRA adapter + tokenizer saved to: {final_dir}")
    print("Merge with the base model at inference time using inference.py "
          "(--merge_and_save) or load the adapter directly with PEFT.")


if __name__ == "__main__":
    main()