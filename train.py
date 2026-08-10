"""Reproducible QLoRA fine-tuning entry point for a Google Colab T4 runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def read_messages(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line)["messages"])
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-file", type=Path, default=Path("train.jsonl"))
    parser.add_argument("--eval-file", type=Path, default=Path("eval.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/adapter"))
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit("Install requirements.txt in a CUDA-enabled Colab runtime first.") from exc
    if not torch.cuda.is_available():
        raise SystemExit("QLoRA training requires a Colab GPU runtime. Select a T4 GPU and retry.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"

    def to_dataset(path: Path) -> Dataset:
        return Dataset.from_dict(
            {
                "text": [
                    tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                    for messages in read_messages(path)
                ]
            }
        )

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map="auto",
        quantization_config=quantization,
        torch_dtype=torch.float16,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    train_config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch",
        max_length=args.max_length,
        fp16=True,
        bf16=False,
        report_to="none",
        gradient_checkpointing=True,
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=train_config,
        train_dataset=to_dataset(args.train_file),
        eval_dataset=to_dataset(args.eval_file),
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.train()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(
            {
                "base_model": args.model_id,
                "method": "QLoRA",
                "train_file": str(args.train_file),
                "train_sha256": sha256(args.train_file),
                "eval_file": str(args.eval_file),
                "eval_sha256": sha256(args.eval_file),
                "epochs": args.epochs,
                "max_length": args.max_length,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved LoRA adapter and reproducibility metadata to {args.output_dir}")


if __name__ == "__main__":
    main()
