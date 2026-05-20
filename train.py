"""LoRA / QLoRA supervised fine-tuning for a ~1B Llama model.

Usage:
    python train.py
"""
from __future__ import annotations

import os
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

import config as C


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model():
    kwargs = {"trust_remote_code": False}

    if C.USE_4BIT:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["torch_dtype"] = torch.bfloat16
        kwargs["device_map"] = "auto"
    else:
        # CPU / small-GPU fallback path. fp32 on CPU; bf16 on CUDA if available.
        if torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, **kwargs)
    model.config.use_cache = False
    return model


def apply_lora(model):
    if C.USE_4BIT:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=C.LORA_R,
        lora_alpha=C.LORA_ALPHA,
        lora_dropout=C.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=C.LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def format_with_chat_template(example, tokenizer):
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def main():
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)

    tokenizer = load_tokenizer()
    raw = load_dataset("json", data_files=C.TRAIN_FILE, split="train")
    dataset = raw.map(
        lambda ex: format_with_chat_template(ex, tokenizer),
        remove_columns=raw.column_names,
    )

    model = apply_lora(load_base_model())

    sft_cfg = SFTConfig(
        output_dir=C.OUTPUT_DIR,
        per_device_train_batch_size=C.BATCH_SIZE,
        gradient_accumulation_steps=C.GRAD_ACCUM_STEPS,
        learning_rate=C.LEARNING_RATE,
        num_train_epochs=C.NUM_EPOCHS,
        max_steps=C.MAX_STEPS,
        warmup_ratio=C.WARMUP_RATIO,
        logging_steps=C.LOGGING_STEPS,
        save_steps=C.SAVE_STEPS,
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        report_to="none",
        seed=C.SEED,
        max_seq_length=C.MAX_SEQ_LEN,
        dataset_text_field="text",
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=sft_cfg,
    )

    trainer.train()
    trainer.save_model(C.OUTPUT_DIR)
    tokenizer.save_pretrained(C.OUTPUT_DIR)
    print(f"\nSaved LoRA adapter + tokenizer to: {C.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
