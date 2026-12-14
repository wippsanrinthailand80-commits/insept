# V4 training on Colab T4 — recipe & budgets

Trainer: `scripts/train_v4.py`. Config: `configs/insept_v4.json`.
Notebook: `notebooks/insept_v4_train_colab.ipynb`.

## From scratch, not fine-tuning

V4 trains from **random initialization** — `nn.init.normal_(std=0.02)` on every
linear/embedding, no pretrained base, no LoRA/QLoRA adapters, no `from_pretrained`
anywhere in the trainer. `--resume` only continues **our own** scratch
checkpoint after a disconnect; it never initializes from another model.

Random init has a checkable signature: first-step cross-entropy ≈ ln(65,636) =
**11.09**. The trainer prints it and warns if the loss is far below that.
`tests/test_train_v4_from_scratch.py` enforces the invariant (and greps the
trainer for any pretrained-loading code).

Published V3/1B/QA weights on HF are **separate checkpoints**; they are not used
to initialize V4.

## What V4 trains on

| Stream | File | Supervision |
| --- | --- | --- |
| Chat QA + roleplay | `data/train_full.jsonl` (12,047 rows) | assistant turns only (`-100` elsewhere) |
| Plain LM / QRaMola | `data/qramola_corpus.txt` (20k lines) + `data/seed_corpus.txt` | next token |

The repo's existing data is the default and is enough for a run. An optional
expansion path converts extra HF datasets into the same two streams:

```bash
pip install datasets
python3 scripts/prepare_v4_data.py --dry-run      # inspect schema + samples
python3 scripts/prepare_v4_data.py                # -> data/v4/{chat.jsonl,lm.txt,manifest.json}
# then train with --data data/v4/chat.jsonl --lm-corpus data/v4/lm.txt data/qramola_corpus.txt
```

Presets live in `data/v4_sources.json`; every source records its license in
`manifest.json`. Review licenses and samples before training on them.

`--lm-prob 0.15` means ~15% of micro-batches are plain-LM windows, which keeps
the QRaMola format and general text flow alive exactly like V3. Assistant-only
masking comes from `src/chat_masking.py`; tokenization-prefix mismatches raise
instead of silently training on the wrong span.

## T4 budgets (16 GB, free Colab)

| Knobs | Effective batch | Tokens/step | Approx. step time | 600 steps |
| --- | --- | --- | --- | --- |
| `--batch-size 4 --grad-accum 4` | 16 | 32,768 | ~10–16 s | ~1.7–2.7 h |
| `--batch-size 2 --grad-accum 8` | 16 | 32,768 | ~9–15 s | ~1.5–2.5 h |
| `--batch-size 8 --grad-accum 2` | 16 | 32,768 | OOM risk at seq 2048 | — |

~1,000 steps ≈ 3–4.5 h on a free T4. Free Colab can disconnect before that;
`--max-steps 600 --save-every 150` is the notebook default for a reason.
Real numbers vary with Colab host, tokenizer output length and CPU padding.
The notebook prints elapsed minutes every 25 optimizer steps.

## Why these flags

- `--grad-checkpointing`: recompute block activations instead of storing them.
  ~30% slower, but seq 2048 becomes feasible on 16 GB.
- Length-bucketed batches (`bucket_batches`): chat examples vary a lot; sorting
  by length before batching cuts padding waste without changing the loss.
- `--max-steps`: Colab sessions are limited; a checkpointed budget beats an
  epoch that never finishes.
- `--save-every`: writes `step-N.pt` so a disconnect costs minutes, not hours.

## Resume semantics (honest)

`--resume last.pt` restores model weights only. The optimizer state and the
cosine position restart from step 0 of the new run. That is documented rather
than hidden: resumed runs are fine for extending training, but they are not a
bit-identical continuation of the original schedule.

## Failure modes

| Symptom | Fix |
| --- | --- |
| CUDA OOM during backward | `--batch-size 2 --grad-accum 8`, keep seq 2048 |
| Loss NaN | lower `--lr` to 1e-4, keep `--grad-clip 1.0`, check data for empty rows |
| Very slow (<1 step/s) | dataset too long per example; check token counts in `--dry-run` |
| Disconnected | re-run with `--resume {OUT}/last.pt` |
| Colab killed `/content` | save `--out` to `/content/drive/MyDrive/...` |

## After training — what to check

```bash
# 1. checkpoint loads with the project's KV wrapper
python3 - <<'PY'
import sys; sys.path.insert(0, 'src')
from tokenizers import Tokenizer
from scratch_kv_cache import load_kv_model
tok = Tokenizer.from_file('tokenizer/tokenizer.json')
model, cfg = load_kv_model('checkpoints/insept_v4/best.pt')
print(cfg, sum(p.numel() for p in model.parameters()))
PY

# 2. QRaMola prefix reuse still matches full prefill
python3 -m pytest tests/test_qramola_kv.py -q

# 3. generated Q&A eval, not just LM loss
python3 scripts/evaluate_qa.py --data predictions.jsonl
```

LM val loss ≠ Q&A correctness. V4 is still an undertrained scratch model; the
RAG layer (`docs/V4_RAG.md`) is what makes answers usable today when paired
with a stronger generator.
