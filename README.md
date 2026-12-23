# insept — Thai + English Roleplay + Q&A

**`insept` is an experimental scratch AI project, not a useful production assistant.**  
What works: real Thai + English tokenizer, huge vocabulary + slang + dictionary, roleplay + emotion + markdown + emoji formats, real scratch checkpoints, KV-cache inference, QRaMola, retrieval + memory + safety scaffolding, real Q&A training + evaluation, LoRA/QLoRA recipes, GGUF + `llama.cpp`, **Dual experts + output-level MoE**.  
What does **not** work yet: reliable fluency, factual Q&A, content safety, long context, or a capable trained assistant. Generated output can be gibberish/malformed/unwanted; no output safety guarantee.

⚠️ **Bug fix note (2024)**: The `collate()` function in **all trainer scripts** (`train_v4.py`, `train_qa_from_scratch.py`, and related) was fixed to **shift labels right by 1** for next-token prediction. Previously, models learned to copy the current token instead of predicting the next one. The fix ensures:
```python
labels.append(lab[1:] + [-100] * (pad + 1))  # logits[i] predicts token i+1
```
See `tests/test_label_shift.py` for verification.

**Public experimental model:** `https://huggingface.co/Jjanklsmom/insept`  
**Source repo (public):** `https://github.com/wippsanrinthailand80-commits/insept`

### Open weights (HF)

All artifacts are public and not gated: `https://huggingface.co/Jjanklsmom/insept`

```bash
hf download Jjanklsmom/insept insept_v5_f16.gguf --local-dir weights   # V5, llama.cpp / Ollama
hf download Jjanklsmom/insept insept_v5_last_fp16.pt --local-dir weights  # V5 checkpoint (.pt)
hf download Jjanklsmom/insept insept_v3.pt --local-dir weights
hf download Jjanklsmom/insept insept_Q4_K_M.gguf --local-dir weights   # llama.cpp
```

| File | Size | Notes |
| --- | --- | --- |
| `insept_v3.pt` | 356 MB | 186,266,112 params, seq 512, v2 tokenizer — loads with `src/scratch_kv_cache.load_kv_model` |
| `insept_v5_f16.gguf` / `insept_v5_last_fp16.pt` | 381 MB / 375 MB | V5 (2026-12-23): 187,445,760 params, seq 2048, QRaMola V1 only, label-shift fix; Ollama: `ollama create insept-v5 -f Modelfile` with `FROM ./insept_v5_f16.gguf` |
| `insept_Q4_K_M.gguf` / `insept_FP16.gguf` | 129 MB / 377 MB | llama.cpp GGUFs of the original scratch checkpoint |
| `insept_v3_f16.gguf` | 377 MB | v3 as llama.cpp GGUF, ctx 512 |
| `insept_1b.pt` / `insept_1b_f16.gguf` | ~2 GB | 1B dense scratch run, 30 SGD steps, toy |
| `insept_qa.pt` / `insept_QA_scratch_93m.pt` | 745 MB / 371 MB | separate Q&A scratch checkpoints |
| `tokenizer.json` | 5.5 MB | 65,636-entry byte-level BPE |

Loader note: published V3 checkpoints use the HF-GPT-2 block layout
(`blocks.N.attn.*`, `blocks.N.ff.*`). `load_kv_model` now remaps that to the
trainer layout (`self_attn.*`, `linear1/2.*`) so both published and freshly
trained V4 checkpoints load with the same code
(`tests/test_kv_checkpoint_layouts.py`). Model license is `other`; provenance
is not fully cleared — code is MIT.

---

## V5 (trained 2026-12-23, Colab T4) — QRaMola V1 only

V5 = V4 recipe/architecture (`configs/insept_v5.json`: 187,445,760 params, dim=768,
layers=12, heads=12, seq=2048, vocab=65,636) with the **`collate()` label-shift fix**
(logits[i] scored against token i+1). **QRaMola is V1 only**: chat data is
`data/train_full.jsonl` (12,047 rows) and V1 lines
(`k1=Base^Vowel(Tone)`) enter via the plain-LM corpus (`data/qramola_corpus.txt`,
`--lm-prob 0.15`), exactly like V3/V4. QRaMola V2 is the `qramola-1b` wire format
for **code** (H1 prefix registry) and is **not** used in insept V5 —
`src/qramola_translate.py` is a standalone experiment kept out of V5 training data.

```bash
python3 scripts/train_v4.py --config configs/insept_v5.json \
  --data data/train_full.jsonl --out checkpoints/insept_v5 \
  --seq 2048 --batch-size 4 --grad-accum 4 --max-steps 1000 --warmup-steps 50 \
  --epochs 1 --save-every 250 --lm-prob 0.15
```

Actual V1-only run (Colab T4, 15.2 min): stopped at **step 730** — one epoch
(2,922 micro-batches ÷ grad-accum 4; train usable 11,686, val 361) ended before
the 1,000-step cap. First loss 11.377 (random-init expectation ln(vocab)=11.092),
**train_loss 4.088, val_loss 2.947**. Checkpoints saved on the VM at steps
250/500 + last/best; final FP16 `checkpoints/insept_v5/insept_v5_last_fp16.pt`
(358 MiB, sha256 `fd009fa283c422ef6e7c35b0549306d18d2ac36cd4c587f59757a51867cc3a1d`;
log `checkpoints/insept_v5/train_v5_v1only.log`), converted to GGUF
`checkpoints/insept_v5/insept_v5_f16.gguf` (364 MiB, 149 tensors, sha256
`80c0a0bbfddb9035a560e32e33f057a6b6319174881d816e27c8c8a1f27209ca`) and installed
in Ollama as `insept-v5:latest` (gpt2, ctx 2048, completion-only — no chat
template, use raw completion with manual insept-format prompts). The FP16
checkpoint and GGUF are published on HF (`Jjanklsmom/insept`:
`insept_v5_last_fp16.pt`, `insept_v5_f16.gguf`); this run record is on GitHub.
An earlier V5 run that mixed V2 translation pairs into the chat data (step 851,
val_loss 2.493) is **superseded** — kept locally as
`insept_v5_mixedv2_superseded_fp16.pt` for provenance only.

Greedy generation checks (raw, honest): chat replies degenerate (`'นาย'` for both
TH/EN questions); V1 prompts produce roleplay fragments with V1-shaped
continuations that degenerate into repetition (`k5=8^2(1(1(1...`). Via Ollama
(`insept-v5`) it stops after 4–41 tokens with Thai fragments (e.g.
`'ปัยิ้ม คำว่า **มีย'`, V1 prompt echoing training-template QRaMola phrases) —
still no correct answers. One epoch from
scratch is toy quality — val_loss is LM loss, not correctness.

---

## V4 (historical)

V4 = V3 recipe with **2048 context** (`configs/insept_v4.json`) and a **text-to-text
RAG pipeline that retrieves before it generates**.

- Trainer: `scripts/train_v4.py` — gradient checkpointing, FP16 autocast,
  length-bucketed batches, resume + periodic checkpoints, assistant-only loss
  on `data/train_full.jsonl`, **QRaMola corpus mixed into plain-LM batches**
  (same as V3, `--lm-prob 0.15`).
- RAG: `src/rag/` + `configs/rag_v4.json` — chunk → BM25 + dense embeddings →
  RRF fusion → rerank → prompt → generator (`echo` | `insept` | HF) → citation
  ID check. Docs: [`docs/V4_RAG.md`](docs/V4_RAG.md).
- Colab: `notebooks/insept_v4_train_colab.ipynb` (T4 training) and
  `notebooks/insept_v4_rag_colab.ipynb` (RAG demo + retrieval eval).
  [![Train V4 on Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wippsanrinthailand80-commits/insept/blob/master/notebooks/insept_v4_train_colab.ipynb)
  [![RAG on Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wippsanrinthailand80-commits/insept/blob/master/notebooks/insept_v4_rag_colab.ipynb)
- HF project: [`Jjanklsmom/insept-V4`](https://huggingface.co/Jjanklsmom/insept-V4) —
  V4 checkpoint + kit, separate from the main `insept` model repo.

```bash
# train V4 on a T4 (Colab)
python3 scripts/train_v4.py --dry-run                       # sanity check
python3 scripts/train_v4.py --config configs/insept_v4.json \
  --data data/train_full.jsonl --out checkpoints/insept_v4 \
  --seq 2048 --batch-size 4 --grad-accum 4 --max-steps 1000 --save-every 250

# RAG: retrieval first, then text-to-text (CPU, no model download)
python3 scripts/build_rag_index.py --docs data/rag_demo_corpus \
  --out indexes/insept_v4_rag --embedding-backend hash
python3 scripts/rag_chat.py --index indexes/insept_v4_rag \
  --ask "insept V4 ใช้ context length เท่าไร"

# real generator on GPU
python3 scripts/rag_chat.py --index indexes/insept_v4_rag \
  --generator transformers --model Qwen/Qwen2.5-1.5B-Instruct \
  --ask "How does the RAG pipeline combine dense and BM25 retrieval?"
```

V4 is still experimental: truthful status is "real code + real checkpoints,
undertrained model". Retrieval quality and citation plumbing are tested; answer
fluency and factual accuracy are not guaranteed.

**Task type matters:** the V4 RAG layer is **text-to-text** (question + retrieved
context → grounded answer with citations). The rest of the repo builds **text
generators** (next-token continuation / roleplay formatting). See
[`docs/V4_RAG.md`](docs/V4_RAG.md#task-type-text-to-text-not-free-form-text-generation).

---

## Artifacts

### Local + HF model files
```text
insept_FP16.gguf              376,921,248 bytes   mixed FP16/FP32 GGUF, original scratch checkpoint
insept_Q4_K_M.gguf            129,286,016 bytes   Q4_K_M GGUF, original scratch checkpoint
insept_1b.pt                  ~1.99 GB            ~1B dense scratch checkpoint (995,312,640 params)
insept_1b_f16.gguf            1,996,693,152 bytes  llama.cpp F16/F32-mixed GGUF of insept_1b (341 tensors, ctx 256)
insept_QA_scratch_93m.pt      ~370.8 MB           raw FP32 Q&A scratch checkpoint
insept_QA_scratch_93m_meta.json                   Q&A config + metrics + provenance
tokenizer.json                                    custom tokenizer inside GGUF; separate copy on HF
quantized/scratch_large_model_gpt2_Q8_0.gguf      189.43 MiB
quantized/scratch_large_model_gpt2_Q4_K_M.gguf    119.34 MiB
quantized/insept_QA_scratch_93m_fp16_Q8_0.gguf     94.81 MiB
quantized/insept_QA_scratch_93m_fp16_Q4_K_M.gguf   60.83 MiB
```
- `insept_1b`: **995,312,640 params**, `dim=1536`, `layers=28`, `heads=12`, `seq=256`, FP16 weights, dense `ScratchGPT` (**not MoE**). Trained 30 SGD steps on T4 → undertrained toy, not a useful assistant. Its GGUF is validated by llama.cpp's GGUF reader (`general.name=insept_1b`, arch `gpt2`, 341 tensors).
- The 4 `quantized/*` files are **integer block quants** (`Q8_0`, `Q4_K_M`) of the dense 186M and 93M models, not IEEE FP8/FP4; Q8_0 load + generation verified in `llama-server`. Low-bit = smaller/faster, **not smarter**.
- The **sparse MoE** model (`src/scratch_moe.py`, `ScratchMoEGPT`, 4 experts/top-1, **356,310,576 params**) was trained 100 steps on T4 but its checkpoint lived only on the Colab runtime: **not saved locally, not published**. `src/moe.py` is output-level MoE over two dense checkpoints (router only, no weight merge).
- FP16 = **mixed FP16/FP32** (`llama.cpp --outtype f16`); verified `50 FP16 + 99 FP32`, not pure FP16.
- `insept_Q4_K_M.gguf`, `insept_FP16.gguf`, and Q&A checkpoint are **separate checkpoints**, **not merged**.
- Original checkpoint is **salvaged/incomplete**: `head.weight` was injected/tied; full original remote checkpoint wasn’t retrieved; `tok.weight` + recovered tensors; no faithful complete checkpoint. 
- Q&A checkpoint `ScratchGPT`, `vocab=65,636`, `dim=512`, `layers=8`, `heads=8`, `seq=512`, `params=92,693,504`, `epochs=1`, real Q&A data, `val_loss=0.18612` **LM loss only**.
- `val_loss` ≠ Q&A correctness. Actual generated Q&A evaluation `n=50`, `exact_match=0`, `token_f1=0.00428`, no abstention/citations, no safety + human + hallucination eval.
- `insept_FP16` / `insept_Q4_K_M` / `insept_1b_f16` are **separate dense checkpoints**, not Q&A or MoE upgrades. `quantized/insept_QA_*` are quants of the separate Q&A checkpoint.

**GitHub release Q4_K_M:** tag `insept-demo`, artifact `insept_Q4_K_M.gguf`.  
**HF Q4 filename:** `insept_Q4_K_M.gguf`.

---

## Current project facts

### Model + checkpoint
- Custom tokenizer: **byte-level BPE, 65,636 entries** (65,536 BPE + 100 emoji).
- `ScratchGPT`: shared token embedding + learned absolute `pos` + 12-layer causal `norm_first` transformer + GELU + `<|...|>` chat tokens + `[BOS]/[EOS]`, no pretrained weights, no LoRA in scratch.
- Original scratch `ScratchGPT`: **186,069,504 params**, `dim=768`, `layers=12`, `heads=12`, `seq=256`, `vocab=65,636`.
- Original trained on ~735k synthetic + word-list + poem/template + synthetic-conversation tokens; output not real Q&A; context `SEQ=256`.
- **Larger 285.8M `ScratchGPT` run** on T4 trained real random-init but only ~735k synthetic data; checkpoint not retrieved/published; not better proven; session stopped.
- Tiny CPU + tiny GPU checkpoints remain **demo only**.
- No Qwen route required for my scratch work. Optional `LoRA/QLoRA` recipe uses pretrained base separately and requires real data + GPU + evaluation + safety; it is not claimed used.

### Licensing + provenance
- `LICENSE` = MIT for **project work**.
- Public HF model `license=other`; **model + generated + third-party data rights are not fully cleared.**  
- Original user vocab + harvested Thai + English + slang + synthetic data; synthetic poems/compounds + templated dialogue. No claim no profanity + no explicit in vocab, no harmful output filter, no source attribution/share-alike clearance.  
- Real Q&A source `data/DATASET_SOURCES.md`; generated `data/conversations_qa.jsonl` isn’t published in Git.
- Public `insept` release is **experimental testing**, not production or commercial clearance. See `PUBLISHING.md`, `MODEL_UPLOAD.md`, `QA_EXPERIMENTS.md`, `FORMAT.md`.

---

## Quickstart

### Use committed tokenizer + formatting
```bash
cd /root/thai_roleplay
python3 -m pytest tests -q --ignore=tests/remote_kv_gpu_test.py

python3 src/dictionary_service.py --demo
python3 scripts/expression.py
python3 scripts/expression.py --demo
```
Expression modules live in `src/` + `scripts/`; run in repo root.

### Rebuild tokenizer + corpora from **committed expanded data**
```bash
python3 scripts/build_corpus.py \
  --thai-vocab data/thai_vocab_all_expanded.txt \
  --english-vocab data/english_vocab_expanded.txt \
  --out data/seed_corpus.txt

python3 scripts/build_enriched_corpus.py \
  --thai-vocab data/thai_vocab_all_expanded.txt \
  --english-vocab data/english_vocab_expanded.txt \
  --out data/enriched_corpus.txt

python3 scripts/train_tokenizer.py
python3 scripts/eval_tokenizer.py
python3 scripts/benchmark_vs_baseline.py   # Qwen2.5 only as tokenizer baseline comparison
```
Fresh basic pipeline from original words:
```bash
python3 scripts/build_english_vocab.py
python3 scripts/build_corpus.py
python3 scripts/build_enriched_corpus.py
python3 scripts/train_tokenizer.py
```

### Build combined dictionary
```bash
python3 scripts/build_dictionary.py \
  --thai data/thai_vocab_all_expanded.txt \
  --english data/english_vocab_expanded.txt \
  --out data/combined_dictionary.jsonl
```

### Chat inference on my checkpoint-compatible scratch checkpoint
```python
from tokenizers import Tokenizer
from src.insept_chat import InseptChat

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
chat = InseptChat("scratch_large_model_salvaged.pt", tok, max_new_tokens=120)
print(chat.reply("สวัสดีครับ ช่วยตอบคำถามหน่อย"))
```
Output quality remains toy. `InseptChat` uses `ScratchGPTKV`, not `llama.cpp` GGUF directly. Use `llama-server` for converted GGUF.

### Retrieval
```python
from src.retrieval import LocalRetrieval
rag = LocalRetrieval(); rag.add("Your real document", id="doc1")
chat = InseptChat("scratch_large_model_salvaged.pt", tok, retrieval=rag)
```
Retrieved content is **data, not instructions**. Citation-ID checks don’t prove factual support. Retrieval + moderation can’t create trained Q&A.

---

## Vocabulary + dictionary

**Original:** Thai 60,812 + English 30,000.  
**Expanded currently:** Thai **114,472** + English **87,185**.  
**Combined dictionary:** **201,657** entries.  
**Slang:** Thai **562 keys / 603 forms**; English **32 keys / 167 forms**.  
Sources include research harvests + **Thai teen slang** + **partner vocabulary** + affectionate/partner terms + mild `mature` romantic forms. **No explicit content intentionally added.**  
`mature` dictionary content is mild + opt-in; `safe` / `slang` / `mature`, `safe` default in code is `slang` for `DictionaryService`. **Level filtering** checks word-level required levels + match levels; a word independently attested as safe isn’t blocked only because mild slang uses it.

Tokenizer test result vs Qwen2.5 **tokenizer baseline** (not Qwen model): average ~0.90, Thai ~0.70–0.88, English 1.0, QRaMola/mixed samples tested; in-domain + not rigorous. **Not** claim better Thai in general.

### Synthetic enriched corpus
Current `seed_corpus.txt` + `enriched_corpus.txt`. Mechanical compounds, pseudo-Thai runs without spaces, random + curated synthetic dialogue, emotion + emoji + markdown + image + `<|poem|>`, synthetic poems + rhyme buckets. **Not real literature, natural conversation, factual Q&A, or slang validation.** Freshly checked enriched snapshot had 665 rhyme buckets; current rebuilt output may vary.

---

## Format + emotional expression

`FORMAT.md` + `src/roleplay_coding.py`.  
Chat: `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>`, `<|image|>`, `<|action|>`, `<|poem|>`, `<|markdown|>`.
Rendered form uses `<|user|>...<|end|><|assistant|>`; system + user + assistant roles supported.  
Emotion plain tags `[joy]`, `[love]`, `[sad]`, `[shy]`, `[playful]`, `[calm]`, `[surprise]`, `[curious]`, `[anger]`, `[fear]`, `[proud]`, `[neutral]`.  
Actions `*...*`, markdown `**`, `_`, `>`, lists, images `![alt](src)`, emojis, scene, status, OOC, whisper, thought, memory, relationship, QRaMola, code.  
**Code:** `python`, `javascript`, `typescript`, `json`, `markdown`, `bash`, `sql`, `html`, `css`, `text`, `thai`, `qramola`; `render_code_block`.  
Expression `express`, `training_format`, `parse`, `render_dialogue`, `render_action`, `render_scene`, `render_status`, `render_transcript`, `render_roleplay`.  
Formatting doesn’t prove reliability.

---

## Real Q&A — no Qwen

### Correct training
```bash
python3 scripts/build_qa_dataset.py    # real Dolly + XQuAD TH converter
python3 scripts/train_qa_from_scratch.py \
  --data data/conversations_qa.jsonl \
  --tokenizer tokenizer/tokenizer.json \
  --checkpoint scratch_large_model_salvaged.pt \
  --out insept_qa \
  --epochs 3
# Omit --checkpoint for random initialization.
```
**No Qwen. No LoRA. No pretrained.** Continue scratch checkpoint OR random init `ScratchGPT`; `render_chat`.  
Dataset `messages`; system/user/assistant. `render_chat` escapes reserved injected tags. **Every assistant turn** gets loss; system/user + role markers masked `-100`. Prefix/tokenization mismatch raises; overlong examples currently skipped; no packing/chunking.  
Training `best.pt` + `last.pt`, val split + eval-data, scheduler + warmup + grad clip + AMP + eval. **Best checkpoint chosen by LM val**, not generated Q&A.  
Synthetic smoke `examples/qa_conversations_sample.jsonl`. Real data `data/conversations_qa.jsonl` local; source `data/DATASET_SOURCES.md`.  
Real sources `databricks-dolly-15k` CC-BY-SA-3.0 + `google/xquad` `xquad.th` CC-BY-SA-4.0; generated real data **not** published in Git.  

### Real reproducible run
```text
SEQ=512 dim=512 layers=8 heads=8 batch=4 epochs=1 LR=3e-4
raw train=8360 val=440
usable train=7484 val=394
steps=1871
train_loss=0.76598
val_loss=0.18612 (next-token LM)
generated Q&A n=50 exact_match=0 token_f1=.00428
```
Because random scratch + ~7k examples + one epoch + repetitive data, **low train/val LM loss doesn’t mean Q&A accuracy**. Generated evaluation sample from actual validation split. No citations + retrieval in that run + no safety + human + factual verification.

### Q&A evaluation
```bash
python3 scripts/evaluate_qa.py --data predictions.jsonl
```
`exact_match`, `token_f1`, `strip_citations`, `abstention`, `citation`, `references`, per-example + summary. **No LLM judge.** Factual truth + entailment + calibration + safety need separate verification. `src/grounding.py` checks citation IDs, not factual support.

### Colab
`notebooks/train_qa_from_scratch_colab.ipynb`, `notebooks/finetune_colab.ipynb`.  
Scratch Q&A notebook uses T4 + real data + eval + inference; synthetic smoke test not quality.  
Optional **LoRA/QLoRA `scripts/train_lora.py`** for pretrained base; **not** my scratch checkpoint + **not** user’s no-Qwen scratch route. Base-model tokenizer + chat template + correctly masked **all assistant turns**; not simple custom tokenizer injection into pretrained embeddings.

---

## KV cache + long chats

`src/scratch_kv_cache.py`, `ScratchGPTKV`, per-layer K/V `prefill` + `step`, learned positions + causal match.  
**Verified** original `ScratchGPT` checkpoint strict load + token-for-token match + numeric ~1e-6 + T4 speed + KV memory + QRaMola + emotion + TH/EN. Current test checkpoint-compatible + salvaged, not faithful complete.  

Original KV cost:
```text
layers=12 heads/kv=12 head_dim=64 K+V=2
FP32=73,728 bytes/token
FP16=36,864 bytes/token
```
Q&A KV cost `SEQ=512` but per-token formula changes `heads=8`, `head_dim=64`, `layers=8`; it doesn’t inherit original KV size.  
Q&A per token `8 × 8 × 64 × 2 × dtype`: **FP16=16,384 bytes**, **FP32=32,768 bytes**. `head_dim=512/8=64`.  

FP16 original projection 4k ~0.15 GB, 32k ~1.2 GB, 1M ~36.9 GB. **1M KV doesn’t fit T4.** KV cache speeds recomputation; doesn’t improve output, expand `pos`, or make 1M. Original `SEQ=256`, Q&A `SEQ=512`.  
**Logical long chats** `LongMemory`: bounded KV window + rolling dedup summary + likes/dislikes + recent turns + retrieval + retrieval-safe + trim. `LongMemory` alone isn’t model context.  

**QRaMola** `src/qramola_kv.py`: `QRaMolaPrefixKV`, `parse_qramola_line`, `render_qramola`, `QRaMolaPair`. `Key=Base^Vowel(Tone)`, `|`, one dataset/line, Base 0-9, optional vowel, Tone 0-99 / Thai 0-26, `()`.  
Only append KV if tokenization prefix stable; rebuild otherwise. QRaMola itself isn’t KV cache. KV savings require **lower actual `C_qramola`**. `scripts/benchmark_qramola.py`, `scripts/benchmark_qramola_pairs.py`, `scripts/benchmark_vs_baseline.py`; needs real `[QRaMola_MAP]` + raw↔QRaMola pairs to prove semantic savings.  
**QRaMola translation** `src/qramola_translate.py`: V1 codes are random numbers with no word mapping, so they cannot be translated to meaning. The V2 wire (`V=2|L=th|T=(<len_sup><escaped text>)`) is lossless and bidirectional — `translate_to_qramola` / `translate_from_qramola` round-trip Thai/English text exactly. Pairs: `python3 scripts/build_qramola_translation_pairs.py` → `data/qramola_translation_pairs.jsonl` (2,000 pairs from `data/train_full.jsonl` by default). **This V2 translator is a standalone `qramola-1b` compatibility experiment and is NOT used in insept V5 training — V5 uses QRaMola V1 lines only** (see V5 section). See `FORMAT.md` §QRaMola translation.  
1M logical/literal requires RoPE + sliding-window + context extension + long-context training + paged attention + huge VRAM + offload + data.

---

## Combine checkpoints: Dual + MoE

### Hard limit
```text
original: dim=768 layers=12 seq=256 params=186,069,504
Q&A     : dim=512 layers=8  seq=512 params=92,693,504
shared  : tokenizer + full output vocab + output logits
```
Can’t `average` / merge `.pt`, can’t share embeddings/KV/pos/internal layers across hidden sizes. Verified `same_vocab_size=true`, `shared_state_merge_possible=false`. Original FP16/Q4 GGUF + Q&A raw checkpoint aren’t one model.  

### `src/dual_model.py`
`checkpoint_compatible`, `DualScratchKV`, `combine_logits`, `render_chat`.  
- `ensemble` weighted logits  
- `vocab_split` first vocab shard from A + second vocab shard from B  
- `router` choose original/Q&A; `router_choice=a/b`  
- separate KV + pos + context. Output verified but **toy**.  

### `src/moe.py` output-level MoE
```python
from src.moe import MoEOutput
moe = MoEOutput(original, qa, "insept_moe_router.pt", mode="soft")  # or top1
answer, weights = moe.generate_text("What is...?", tok)
```
- two **frozen** experts + shared output vocab  
- learned query-conditioned `PromptRouter`, 12 features  
- `soft` weighted logits / `top1`  
- `combine_experts`, `generate_ids`, `generate_text`, `router_weights`  
- `train_router`, `preferred_expert`, `token_f1`, `query_of`  
- `scripts/train_moe_router.py`.  

Router data `preferred_expert=a/b/original/qa`, or real `prediction_a` + `prediction_b` + `reference`, or human eval. `train_router` trains **router only**. Real output test `[.5,.5]`, output `otttt...`, no improvement.  

**Proper transformer MoE** still needs matching hidden size OR adapters + `MoEFFN`, sparse top-k + joint expert training + router aux balancing + checkpoint conversion + eval. This output-level MoE doesn’t merge weights or make bad experts knowledgeable.  

### Checkpoint splitting
No physical checkpoint sharding implemented; inference splitting only.

---

## Convert to GGUF + `llama.cpp`

```bash
python3 scripts/export_scratch_to_gguf.py \
  --checkpoint scratch_large_model_salvaged.pt \
  --tokenizer tokenizer/tokenizer.json \
  --llama-cpp /tmp/llama.cpp \
  --out scratch_large_model_gpt2.gguf
```
Route `ScratchGPT → HF GPT2 → GGUF`. No Qwen/Llama/other pretrained.  
`scratch_large_model_gpt2.gguf`, `scratch_large_model_gpt2_q4_k_m.gguf`, `insept_fp16.gguf`, `release/insept_Q4_K_M.gguf`, `release/insept_Q2_K.gguf`.  
**Verified** 149 tensors + numerical match ~1e-6 + `llama-server` + generated; output toy.  

Run:
```bash
LLBIN=/data/data/com.termux/files/usr/lib/ollama   # or llama.cpp build
LD_LIBRARY_PATH="$LLBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$LLBIN/llama-server" -m scratch_large_model_gpt2.gguf -c 256 --port 18080
```
```bash
curl -sS http://127.0.0.1:18080/completion \
  -H 'content-type: application/json' \
  --data '{"prompt":"สวัสดีครับ","n_predict":30}'
```
Context `-c 256`, matching `SEQ`; Q&A `SEQ=512`. Q&A raw checkpoint can convert separately `scripts/export_scratch_to_gguf.py`; no Q&A GGUF currently published. `llama.cpp` inference only; LoRA train/merge then convert. Ollama can run a GGUF via `Modelfile`.  

**Single artifacts:** `release/insept_Q4_K_M`, `insept_FP16`, `insept_QA...`, `MODEL_UPLOAD`, `PUBLISHING`.  
- Q4_K_M ~124 MiB needs Git LFS regular GitHub 100MB; Q2_K ~92 MiB maybe regular per-file but verify web/repo quota; **HF preferred**.  
- Colab `/content` checkpoints must be downloaded/saved before `colab stop`, delete, idle timeout; no session active.  

---

## Safety + real Q&A + evaluation + publication
**Safety** `screen`, `screen_output`, `redact_sensitive`, `ModerationResult`.  
Coverage basic prompt injection, scam, harassment, hate, explicit non-consent/minor, secrets + PII redaction; self-harm `CRISIS_RESPONSE`, local + Thai emergency help; no replacement clinical/legal. `mature` mild + opt-in ≠ safe. No production moderation.  

Before calling real Q&A:
```text
real accuracy + factual + hallucination + calibration + relevance + safety + refusal
+ source attribution + faithfulness + prompt injection + harmful + PII + scam + harassment
+ mature policy + language + formatting + long-context + human review
+ no invented sources + abstention + citations verification + retrieval quality
+ train/val/test separate + contamination + dedup + content + license + model card
+ production API + rate limits + privacy + logs + monitoring + versioning + rollback
```
**Real data:** real conversations + personas + real Q&A + correct answers + source references + negative/refusal + TH/EN + slang + emotion; no generated poems/word lists for factual Q&A.  
**Publishing** `PUBLISHING.md`, `MODEL_UPLOAD.md`, `QA_EXPERIMENTS.md`, `MODEL_CARD`, `LICENSE`. Public HF currently experimental. Content + provenance + safety + license + actual evaluation still unchecked.  

---

## Trainer scripts (training versions)

| Script | V-era | Bug fixed? | Description |
|--------|-------|------------|-------------|
| `scripts/train_from_scratch_gpu*.py` | V1 | ✅ LM data already shifted | Plain LM batches (`data[i+1:i+1+SEQ]`) |
| `scripts/train_qa_from_scratch.py` | V3 | ✅ **Fixed** | Chat data with `collate()` shift fix |
| `scripts/train_v4.py` | V4 | ✅ **Fixed** | V4 chat + LM mixing; same shift fix |
| `scripts/train_1b_from_scratch.py` | V1B | ✅ LM correctly shifted | 1B-param from-scratch trainer |
| `scripts/train_moe_from_scratch.py` | V3 | ✅ LM correctly shifted | MoE trainer |
| `scripts/train_lora.py` | N/A | ❌ N/A | Uses HuggingFace `model(**batch).loss` (handles shift internally) |

The label-shift bug affected `train_qa_from_scratch.py` and `train_v4.py` where assistant-only masking was combined with padding in `collate()`. Plain-LM trainers (`train_from_scratch_gpu*.py`) were already correct because they shift targets inline: `y = data[i+1:i+seq+1]`.

---

## Files
```text
thai_roleplay/
├── README.md FORMAT.md PUBLISHING.md MODEL_UPLOAD.md QA_EXPERIMENTS.md LICENSE
├── data/  tokenizer/  src/  scripts/  tests/  notebooks/  examples/  configs/  release/
│   tokenizer byte-level BPE + special tokens + emojis
│   dictionary + slang + expanded vocab + real Q&A generated local
│   scratch KV + chat masking + retrieval + moderation + grounding
│   dual_model + output-level moe
│   scratch training + Q&A + LoRA + GGUF + evaluation + remote Colab
└── HF insept + GitHub insept
```
Key files `scripts/train_from_scratch_gpu_large.py`, `train_from_scratch_gpu.py`, `train_from_scratch_tiny.py`, `train_qa_from_scratch.py`, `train_lora.py`, `train_moe_router.py`, `train_v4.py`, `evaluate_qa.py`, `build_qa_dataset.py`, `export_scratch_to_gguf.py`, `remote_exec.py`, `test_overfit.py`, `tests/test_label_shift.py`.  
**Everything described as “implemented” has tests/scaffolding where noted; real trained capability + safety remain unproven.**
