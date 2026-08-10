"""Lazy QLoRA adapter inference used only after retrieval/policy checks pass."""

from __future__ import annotations

import os
import re


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


class EvidenceGenerator:
    """CPU-safe local-preview generator; production uses AdapterGenerator instead."""

    def answer(self, _question: str, context: str) -> str:
        first_excerpt = context.split("\n", maxsplit=1)[-1]
        first_excerpt = re.sub(r"\s+", " ", first_excerpt).strip()
        return f"Relevant wording from the selected terms: {first_excerpt[:650]}"


class AdapterGenerator:
    def __init__(self, model_id: str | None = None, adapter_path: str | None = None):
        self.model_id = model_id or os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.adapter_path = adapter_path or os.getenv("ADAPTER_PATH", "artifacts/adapter")
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt before loading the model.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("This preview requires a CUDA T4 or comparable GPU runtime.")

        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            # A free Colab T4 supports fp16, whereas bf16 requires newer GPU hardware.
            bnb_4bit_compute_dtype=torch.float16,
        )
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            device_map="auto",
            quantization_config=quantization,
            torch_dtype=torch.float16,
        )
        self._model = PeftModel.from_pretrained(base, self.adapter_path)
        self._model.eval()
        self._tokenizer = tokenizer

    def answer(self, question: str, context: str) -> str:
        self._load()
        assert self._model is not None and self._tokenizer is not None
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a cautious loan-terms assistant. Answer only from the supplied "
                    "source excerpts. Do not give financial or legal advice. If the excerpts "
                    "do not support an answer, reply exactly: Not stated in the terms. "
                    "Do not add any citations: the application attaches verified source links. "
                    "Do not invent document names, pages, rates, or clauses."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nApproved excerpts:\n{context}",
            },
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        generated = self._model.generate(
            **encoded,
            max_new_tokens=220,
            do_sample=False,
            pad_token_id=self._tokenizer.eos_token_id,
        )
        answer_ids = generated[0][encoded["input_ids"].shape[1] :]
        return self._tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
