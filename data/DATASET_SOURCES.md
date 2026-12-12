# Real Q&A dataset sources

- `databricks/databricks-dolly-15k` — CC BY-SA 3.0; English instruction/Q&A.
- `google/xquad` `xquad.th` — CC BY-SA 4.0; real Thai extractive Q&A.

Converted to my `messages` chat format. Basic secret + email redaction + empty filtering. **No claim** for explicit/harmful-content scan, hallucination verification, privacy review, dedup beyond source, or license compatibility. Real data requires source attribution + share-alike review before publishing derivatives.

XQuAD full contexts are excerpted around answer spans to fit short `SEQ=256`.
