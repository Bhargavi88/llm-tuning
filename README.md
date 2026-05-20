# Fine-tuning Llama 3.2 1B Instruct — Beginner Starter

This repo is a minimal, beginner-friendly setup for fine-tuning a ~1B parameter
LLM (Meta's **Llama-3.2-1B-Instruct**) on a small instruction dataset using
**LoRA** (parameter-efficient fine-tuning). It is designed so you can:

1. Run a tiny **smoke test on CPU** first (to confirm the pipeline works).
2. Switch to **QLoRA on a single GPU** when you have one.

---

## 1. What is fine-tuning, in plain words?

A pretrained LLM already "knows English." Fine-tuning nudges it to follow a
particular style, format, or domain by showing it `(prompt, response)` examples.

- **Full fine-tuning** updates every weight — for 1B params that's ~4 GB of
  trainable weights and needs a real GPU.
- **LoRA / QLoRA** freezes the base model and trains tiny "adapter" matrices
  (often <1% of params). It's much cheaper and is the standard beginner path.

This starter uses **LoRA** (and optional 4-bit QLoRA on GPU).

---

## 2. Prerequisites

### Hugging Face access (one-time)
Llama 3.2 is **gated**. You must:

1. Create a free account at https://huggingface.co
2. Visit https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct and click
   "Agree and access repository."
3. Create a token at https://huggingface.co/settings/tokens (read scope).
4. Run `huggingface-cli login` and paste the token.

> If you'd rather skip the license step, change `MODEL_ID` in `config.py` to
> an ungated 1B model like `HuggingFaceTB/SmolLM2-1.7B-Instruct` or
> `Qwen/Qwen2.5-1.5B-Instruct`.

### Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Bring your data

**Read `data/SHAPING.md` first** — it explains when fine-tuning is the right
tool (vs. RAG), how many examples you actually need, and the most common
beginner mistakes. `data/synth_template.md` has a prompt for bootstrapping
synthetic Q&A from your source documents, and `data/your_data_template.jsonl`
is a starter template you can fill in.

Drop your examples into `data/train.jsonl`, one JSON object per line:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

A tiny sample is already provided so you can run end-to-end immediately. Replace
it with your own data when ready. **Rule of thumb:** for a noticeable behavior
change you usually want at least a few hundred high-quality examples.

---

## 4. Run the smoke test (CPU-friendly)

```bash
python train.py
```

The default config trains for only a handful of steps on a few examples — just
enough to confirm the loop works on a laptop CPU in a few minutes. The LoRA
adapter is saved to `./outputs/`.

Then test the tuned model:

```bash
python infer.py --prompt "Explain LoRA in one sentence."
```

---

## 5. Scale up to a real GPU run

When you have access to a GPU (Colab T4 / RTX 3060 / A10 / etc.), open
`config.py` and switch to the GPU profile:

- Set `USE_4BIT = True` (enables QLoRA — fits 1B easily in <6 GB VRAM).
- Increase `MAX_STEPS` / `NUM_EPOCHS`.
- Increase `BATCH_SIZE` and `MAX_SEQ_LEN`.

Everything else stays the same.

---

## 6. What's in this repo

| File | Purpose |
|---|---|
| `config.py` | All knobs in one place (model id, LoRA, training args). |
| `train.py`  | Loads model, applies LoRA, runs SFT with `trl.SFTTrainer`. |
| `infer.py`  | Loads base + LoRA adapter and generates a response. |
| `data/train.jsonl` | Tiny sample dataset to demo the pipeline. |
| `requirements.txt` | Pinned-ish deps that work together. |
| `notebooks/finetune_llama32_1b_colab.ipynb` | Same flow as a Colab T4 notebook. |

---

## 7. Common pitfalls

- **"401 / gated repo"** — you didn't accept the Llama license or didn't run
  `huggingface-cli login`.
- **Out of memory** on GPU — lower `BATCH_SIZE`, lower `MAX_SEQ_LEN`, or enable
  `USE_4BIT = True`, or use `gradient_accumulation_steps`.
- **Loss stays flat / model didn't learn** — too few steps, learning rate too
  low, or your dataset is too small/inconsistent.
- **CPU training is slow** — that's expected. CPU is only for verifying the
  pipeline; do real training on a GPU.

---

## 8. Where to go next

- Read about LoRA: https://huggingface.co/docs/peft/conceptual_guides/lora
- TRL `SFTTrainer` docs: https://huggingface.co/docs/trl/sft_trainer
- Try DPO/ORPO once SFT works, for preference tuning.
