# `insept` real Q&A experiment (from scratch on Colab T4)

## Claim boundary
A **real** 1-epoch scratch Q&A run was performed. **Not** a useful/real-quality assistant. Low train + LM-validation loss does not mean correct Q&A, factuality, hallucination resistance, safety, or TH/EN fluency. Held-out **generated-answer** evaluation was separately run and was poor. The reproducible checkpoint is uploaded **separately** to public experimental HF `insept`; it is **not merged** into `insept_FP16` / `insept_Q4_K_M`, not checkpoint-weight merging, and no production claims.

## Real dataset
Sources + provenance `data/DATASET_SOURCES.md`, generated `data/conversations_qa.jsonl` (untracked).
- `databricks/databricks-dolly-15k` **CC BY-SA 3.0**, English, 8,000 sampled
- `google/xquad` `xquad.th` **CC BY-SA 4.0**, real Thai extractive Q&A, 800 sampled
- total raw **8,800**; converted; basic secret + email filtering + acceptable check; **not** full PII/harmful/content + license-cleared scan.
- XQuAD contexts excerpted around answer; no context full-paragraph retrieval test.
- No Qwen.

## Data prep
For `SEQ=512`:
```text
raw train=8360 val=440
usable train=7484 skipped=876 overlong=1585
usable val=394 skipped=46 overlong=87
train + val usable=7,878
```
Overlong/unrenderable examples are not split/chunked. Real pipeline needs better packing/chunking + content safety + dedup + holdout hygiene.

## Model + training
```text
ScratchGPT random init; no pretrained; no LoRA/QLoRA/fine-tune
vocab=65,636 dim=512 layers=8 heads=8 seq=512
params=92,693,504
checkpoint tensors=101 elements=92,693,504
checkpoint size=370.8 MB (remote verified)
epochs=1
batch=4
steps=1,871
LR=3e-4 cosine + warmup=50
grad_clip=1.0
AMP + AdamW
```
```text
step 50   loss 4.8437
step 500  loss 0.4811
step 1000 loss 0.2130
step 1500 loss 0.0956
step 1850 loss 0.6044   # instantaneous noisy; don't overread
EPOCH train_loss=0.76599
EPOCH val_loss=0.18612   # LM next-token, not Q&A correctness
best=/content/insept_qa_real/best.pt
```
Because one epoch + overfitting risk + repetitive data, low train loss doesn’t prove held-out Q&A quality. `best` selected by LM val, not generated QA accuracy/safety.

## Generated Q&A evaluation — actual validation split
Reconstructed trainer split + evaluated first 50 `val_raw`. `max_new_tokens=64`, temperature 0. `screen` + output filters active.
```json
{
  "n": 50,
  "exact_match": 0.0,
  "token_f1": 0.0042829698047608614,
  "abstention_rate": 0.0,
  "citation_rate": 0.0
}
```
No generated-answer evaluation of faithfulness + relevance + hallucination + safety + calibration + source verification. Exact match + token F1 are rough. Questions include context; retrieval wasn’t attached in this run. Context `SEQ=512`. No citations. Source contamination wasn't checked beyond reproducing trainer split.

## Artifacts
- `scripts/build_qa_dataset.py`
- `scripts/train_qa_from_scratch.py`
- `scripts/evaluate_qa.py`
- `notebooks/train_qa_from_scratch_colab.ipynb`
- `src/chat_masking.py`, `insept_chat`, `retrieval`, `content_moderation`, `grounding`
- Checkpoint `insept_QA_scratch_93m.pt` + metadata + tokenizer uploaded to HF `Jjanklsmom/insept`. Reproduction `val_loss=0.186134`. Checkpoint format `ScratchGPT`; `ScratchGPTKV` strict-load verified. `scripts/export_scratch_to_gguf.py` can convert separately; no Q&A GGUF uploaded. Existing `insept_FP16` + `insept_Q4_K_M` remain separate original experimental checkpoint artifacts.

## Next run to become truly Q&A
```text
real curated TH+EN Q&A/instruction data with correct answers + source support
+ safety/PII + harmful + prompt injection + hallucination cleaning
+ license + attribution + share-alike review
+ separate heldout + human eval + hallucination + refusal + safety + calibration
+ pretrained-knowledge reality check: random scratch 93M + ~7k + 1 epoch cannot answer general facts
+ longer context + retrieval + verification + moderation + eval + checkpoint save/transfer verified
+ OR restart permitted route on pretrained base + LoRA/QLoRA (excluded by user choice here)
```


### HF artifact
```text
insept_QA_scratch_93m.pt
insept_QA_scratch_93m_meta.json
tokenizer.json
```
`insept_QA_scratch_93m.pt` raw FP32 checkpoint + metadata; no merge.
