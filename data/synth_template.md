# Prompt template for bootstrapping Q&A pairs from your documents

Feed this to a strong model (Claude, GPT-4-class) one passage at a time. Then
**review every pair by hand** before adding it to `train.jsonl`.

---

## The prompt

> You are helping me build a fine-tuning dataset for a domain-specific Q&A
> chatbot. I will give you a passage from our documentation. Generate exactly
> **3 question/answer pairs** that satisfy ALL of these rules:
>
> 1. The questions must be answerable **only from the passage** — no outside
>    knowledge.
> 2. The questions should sound like things a real user (not a quiz writer)
>    would ask. Vary phrasing: imperative, casual, formal, partial sentence.
> 3. Answers must be **2-4 sentences**, factually grounded, no filler
>    ("Great question!", "Certainly!").
> 4. At least one of the three should require **combining multiple sentences**
>    from the passage, not just copying one.
> 5. If the passage is too thin to support 3 quality questions, return fewer.
>    Do not invent facts.
>
> Output strict JSON, one object per line (JSONL), shape:
> `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
>
> Passage:
> """
> <PASTE ONE ~500-WORD PASSAGE HERE>
> """

---

## After generation: the curation checklist

For each generated pair, ask yourself:

- [ ] Is the answer **factually correct** per the source passage?
- [ ] Is the answer **complete** — would I be satisfied receiving it?
- [ ] Is the question phrased like a **real user**, not a textbook?
- [ ] Does it **duplicate** an existing example in style or content? (If so, drop.)
- [ ] Is the answer **free of generic filler** ("As an AI...", "I hope this helps")?

Aim for a ~50% accept rate. If you're keeping 90% you're not being strict enough.

---

## Don't forget the refusal examples

After generating positives, also hand-write 10-15% **negatives**:

```json
{"messages": [
  {"role": "user", "content": "What's the SLA for the enterprise plan?"},
  {"role": "assistant", "content": "I don't have information about the enterprise SLA. Please check with our sales team at sales@example.com."}
]}
```

These teach the model to admit ignorance instead of fabricating.
