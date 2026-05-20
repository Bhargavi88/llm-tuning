# Shaping your data for a domain Q&A model

You said you want a chatbot that answers questions about your domain, and you
have fewer than 50 examples today. Read this before you spend hours fine-tuning
— it will save you from a common beginner trap.

---

## TL;DR — which tool for which job?

| Goal | Best tool |
|---|---|
| "Answer questions using facts from **my documents**." | **RAG** (retrieval + base instruct model). Fine-tuning will hallucinate. |
| "Always answer in our brand voice / a specific JSON schema / a fixed format." | **SFT** (fine-tuning). A few hundred clean examples is enough. |
| "Handle a specialized task the base model is bad at (e.g. parse our log lines)." | **SFT**. |
| "Inject thousands of facts the base model doesn't know." | **RAG**, or continued pretraining (heavy). Not SFT. |

**Rule of thumb:** if a human could solve the task given the right reference
text in front of them, you want **RAG**. If the task is about *how* to respond,
not *what facts* to use, you want **SFT**.

For your case (domain Q&A) the realistic production pipeline is:
**RAG on a base instruct model**, plus optionally a small SFT pass to make the
model adopt a specific answer *format* or *tone* given retrieved context.

---

## If you still want to learn SFT end-to-end (recommended for beginners)

You can absolutely use this repo to learn the pipeline. The trick is to either:

- **Pick a style/format task** with the data you have (e.g. "answer in 2
  sentences, always end with a follow-up question"). 50 well-crafted examples
  can move the needle on that.
- **Bootstrap synthetic Q&A** from your source documents using a stronger
  model, then hand-curate. See `synth_template.md` in this folder.

---

## How much data do you actually need?

These are rough numbers for a 1B model with LoRA:

| Examples | What you can realistically achieve |
|---|---|
| <50 | Few-shot prompting will beat SFT. Use this only as a smoke test. |
| 50–300 | Narrow style / format adaptation. Pick **one** behavior to teach. |
| 500–5,000 | Sweet spot for most beginner SFT projects. |
| 5,000+ | Diminishing returns unless task is broad. Focus on quality + dedup. |

Quality > quantity. 200 carefully written examples beats 2,000 noisy ones.

---

## The required data shape

One JSON object per line in `data/train.jsonl`:

```json
{"messages": [
  {"role": "system",    "content": "You are a concise support agent for AcmeCorp."},
  {"role": "user",      "content": "How do I reset my password?"},
  {"role": "assistant", "content": "Go to acme.com/reset, enter your work email, then follow the link we send within 5 minutes."}
]}
```

Notes:
- The `system` message is optional but useful for setting role/style consistently.
- Multi-turn is allowed — just keep alternating `user` / `assistant`.
- **Only the assistant turns are the "answer" you're teaching.** The user turns
  are conditioning context.
- Keep responses focused; don't include filler like "Great question!".

---

## A good 8-example seed set (illustrative)

Imagine AcmeCorp is a SaaS company. A *quality* mini-dataset looks like:

1. Common question, short answer.
2. Common question, multi-step answer.
3. Question the model should **refuse / escalate** ("Can I get my coworker's password?").
4. Out-of-scope question (model should say it doesn't know / redirect).
5. Edge case where the obvious answer is wrong.
6. A multi-turn clarification ("What plan are you on?" -> user replies -> answer).
7. Same intent worded differently (paraphrase robustness).
8. Question that requires combining two pieces of info.

If you can write 50 examples that look like that mix, you have a real
fine-tuning dataset. If you can only write 8, you have a **few-shot prompt** —
use it as a system prompt instead, no training needed.

---

## A practical workflow for bootstrapping data from documents

If you have source docs (PDFs, wiki, website) and no Q&A pairs:

1. Chunk the docs into ~500-word passages.
2. For each passage, ask a strong model (Claude, GPT-4-class) to generate
   3 diverse `(question, answer)` pairs grounded in that passage.
3. **Curate manually.** Throw out vague, redundant, or hallucinated pairs.
   This step is the whole point — synthetic data without curation is junk.
4. Add a "refusal" / "I don't know" category by hand. ~10-15% of your set.
5. Hold out ~10% as a validation set (don't train on it).

See `synth_template.md` for a copy-pasteable prompt to feed a stronger model.

---

## Once you have data, common mistakes

- **Leaking the answer in the user turn.** Don't paste the doc into the user
  message at training time unless you also do that at inference time.
- **One template repeated 500 times.** The model learns the template, not the
  task. Vary phrasings.
- **No negative / refusal examples.** Models become over-eager and confidently
  wrong. Mix in 10-15% "this isn't covered" answers.
- **No validation split.** You'll have no idea if training helped or hurt.
