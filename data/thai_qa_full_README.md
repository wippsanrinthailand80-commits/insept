---
language:
- th
license:
- mit
- cc-by-sa-4.0
tags:
- thai
- question-answering
- instruction
- extractive-qa
task_categories:
- question-answering
- text-generation
size_categories:
- 1K<n<10K
---

# insept-thai-qa

A Thai-first QA / instruction dataset for developers, published open-weight.

**Not LLM-generated. Not LLM-verified.** Rows are real, licensed data that was
downloaded, reformatted to a `messages` schema, and deduplicated.

## Rows

| Rows | Format |
|---:|---|
| 8,823 | `messages` (system / user / assistant) |

## Sources

| Source | License | Rows |
|---|---|---:|
| `SuperAI2-Machima/ThaiQA_LST20` | MIT | ~7,643 |
| `google/xquad` `xquad.th` | CC BY-SA 4.0 | 1,190 |

XQuAD-Thai is extractive QA: each user turn includes the source passage plus
the question, and the assistant answer is the original gold answer span.

## Schema

```json
{
  "messages": [
    {"role": "system", "content": "คุณคือผู้ช่วย AI ..."},
    {"role": "user", "content": "จากบทความ:\n<passage>\n\nคำถาม: <question>"},
    {"role": "assistant", "content": "<answer>"}
  ],
  "source": "XQuAD-th CC-BY-SA-4.0"
}
```

## Usage

```python
from datasets import load_dataset
ds = load_dataset("Jjanklsmom/insept-thai-qa")
print(ds["train"][0])
```

## Notes for developers

- Predominantly extractive short-answer QA. It is a good base for Thai QA
  fine-tuning, but it is small — combine with your own conversational data.
- XQuAD-Thai carries **CC BY-SA 4.0** (share-alike). SuperAI2 is MIT. Review
  both licenses for your use case, especially commercial.
- No train/validation split is enforced here; split client-side.
- No moderation or PII scrub was applied beyond reformatting.

## License

Mixed: MIT (SuperAI2 ThaiQA_LST20) and CC BY-SA 4.0 (XQuAD-Thai). This
collection itself adds no new content beyond reformatting.