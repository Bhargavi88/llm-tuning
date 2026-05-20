"""Load base model + trained LoRA adapter and generate a reply.

Usage:
    python infer.py --prompt "Explain LoRA in one sentence."
"""
from __future__ import annotations

import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as C


def build_pipeline(adapter_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        C.MODEL_ID,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return tokenizer, model


def generate(tokenizer, model, user_prompt: str, max_new_tokens: int = 200) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0, inputs.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=C.OUTPUT_DIR)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    args = ap.parse_args()

    tokenizer, model = build_pipeline(args.adapter)
    reply = generate(tokenizer, model, args.prompt, args.max_new_tokens)
    print(reply)


if __name__ == "__main__":
    main()
