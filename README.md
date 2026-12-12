# insept — Thai + English Roleplay + Open Expression Format

**Everything here is open-weight / MIT licensed** (`LICENSE`). Tokenizer JSON,
vocabularies, scripts, and generated corpora can be reused and redistributed.

## What I found in your data

Two files, both copied into `data/`:

- `thai_vocab_30000.txt` — 30,000 unique Thai words, 620 KB
- `thai_vocab_all.txt` — **60,812 unique Thai words, 1.5 MB** (used now).
  Strict superset: all 30,000 old words + 30,812 new ones.

Each line is a **single Thai word/phrase** (`กก`, `กฎหมาย`, `ไฮโดรเจน`, ...).
It is a **vocabulary word list**, NOT a corpus of sentences/dialogue — no
grammar, no conversation. Useful for a tokenizer, not enough for an LLM.

## Reality check (CPU only, ~5.5 GB RAM)

| Goal | Feasible here? |
|---|---|
| Train a Thai+English tokenizer from scratch | ✅ Yes — done in this project |
| Compose word combinations + poems to enrich the corpus | ✅ Yes — done |
| Train a roleplay LLM from scratch | ❌ No — needs months/years + a GPU cluster |
| Fine-tune a model on CPU | ❌ Not with this RAM |
| Run a small pretrained model via llama.cpp (quantized) | ⚠️ Slow but possible |
| Fine-tune with LoRA | ⚠️ Needs GPU/cloud (Colab free T4 works) |

This project delivers the tokenizer + expression layer, not a fake model.

## Quickstart

```bash
cd /root/thai_roleplay

# 1. English vocab (30k words) — downloads public word lists
python3 scripts/build_english_vocab.py

# 2. Seed corpus from the word lists + basic bilingual roleplay templates
python3 scripts/build_corpus.py

# 3. Enriched corpus: novel compounds + synthetic poems + expressive lines
python3 scripts/build_enriched_corpus.py

# 4. Train the tokenizer on BOTH corpora (byte-level BPE, target 65,536)
python3 scripts/train_tokenizer.py

# 5. Evaluate efficiency, round-trip, emoji/emotion/image samples
python3 scripts/eval_tokenizer.py

# 6. Benchmark vs Qwen2.5 (downloads ~7 MB baseline once)
python3 scripts/benchmark_vs_baseline.py

# 7. See the emotional-expression layer in action
python3 scripts/expression.py --demo

# 8. Build the combined TH/EN dictionary (201,453 entries)
python3 scripts/build_dictionary.py --thai data/thai_vocab_all_expanded.txt \
    --english data/english_vocab_expanded.txt --out data/combined_dictionary.jsonl

# 9. Four-agent dictionary search (TH + EN + slang, mature opt-in)
python3 src/dictionary_service.py --demo

# 10. KV-cache planner + bounded long memory / likes simulation
python3 src/long_memory.py

# 11. Larger model configs + GPU training recipe
python3 scripts/make_model_config.py --size 1B
python3 scripts/train_lora.py --dry-run

# 12. REAL from-scratch tiny model (demo, gibberish output, ~10 min on CPU)
python3 scripts/train_from_scratch_tiny.py --steps 500
```

Requires `tokenizers` (installed: 0.23.3). No GPU needed.

## What the enriched corpus adds

`data/enriched_corpus.txt` (2.7 MB) is generated mechanically from your word list:

1. **30,000 novel compounds** — 2–3 Thai words joined with no spaces (real Thai
   has no inter-word spaces), plus joined/hyphenated English word pairs.
2. **4,000 synthetic Thai poems** — 4-line stanzas whose line endings come from
   the same rhyme bucket (452 buckets with ≥20 words), marked `<|poem|>`.
3. **10,000 expressive roleplay lines** — `[emotion]` tags, emojis, `*actions*`,
   `**markdown**`, `![alt](image.png)` images, `<|image|>` placeholders,
   TH/EN/code-switching.

⚠️ The poems/compounds are **word-composition exercises**, not real literature
or natural conversation. They teach subword boundaries and more word
combinations; the bot is **not** required to compose poems with users. Real
conversation data is still needed for a real model.

## Output

- `data/thai_vocab_all.txt` — your original 60,812-word list
- `data/thai_vocab_all_expanded.txt` — expanded **114,268 Thai** words
- `data/english_vocab_30000.txt` — 30,000 frequency-ordered English words
- `data/english_vocab_expanded.txt` — expanded **87,185 English** words
- `data/seed_corpus.txt`, `data/enriched_corpus.txt`
- `data/combined_dictionary.jsonl` — 201,453 words + slang
- `tokenizer/tokenizer.json` — **default**: 65,636 vocab (65,536 BPE + 100 emoji)
- `tokenizer/tokenizer_v1_65k.json` — previous checkpoint backup
- `tokenizer/tokenizer_32k.json` — smaller 32,768-token variant (earlier corpus)
- `tokenizer/eval_report.txt`, `tokenizer/benchmark_report.txt` — default metrics
- `tokenizer/*_32k.txt` — comparison reports

## Tokenizer design

- **Byte-level BPE**, shared TH/EN vocab: encodes any Thai text (no UNK),
  merges frequent Thai sequences so common words cost fewer tokens.
- **100 emojis are single, non-special added tokens** — 1 token each, and they
  survive `decode(..., skip_special_tokens=True)`.
- **Special/control tokens**: `<|user|>`, `<|assistant|>`, `<|system|>`,
  `<|end|>`, `<|image|>`, `<|action|>`, `<|poem|>`, `<|markdown|>`, plus
  `[PAD]/[UNK]/[BOS]/[EOS]/[CLS]/[SEP]/[MASK]`.
- Emotion tags (`[joy]`, `[sad]`, ...) are deliberately **plain text**, not
  special tokens, so they stay editable without retraining.
- `scripts/expression.py` + `FORMAT.md` define the open markdown/emotion/image
  format and render tagged text (`express`, `training_format`, `parse`).

## Measured result

`tokenizer/benchmark_report.txt` vs Qwen2.5 (151,665 vocab):

| Text | Ours (65,636) | Qwen2.5 | Ours/Qwen |
|---|---|---|---|
| Thai samples | 21–27 tokens | 26–32 tokens | **0.70–0.88** |
| English | 14 | 14 | 1.00 |
| Mixed TH/EN | 22 | 23 | 0.96 |
| Emoji sample | 21 | 21 | 1.00 |

- ~10% fewer tokens on the samples on average with a 2.3× smaller vocab.
- Emojis are 1 token each; all samples round-trip losslessly (`eval_report.txt`).
- ⚠️ Caveat: in-domain on your supplied word list; unseen text may score worse.
  This is a useful signal, not a rigorous general benchmark.

## Long chats: KV cache, 1M KV vs 1M logical memory

**Roleplay coding/output types:** `src/roleplay_coding.py` adds scene/status,
dialogue/action/narration/thought, OOC/whisper, emotion, image, poem, markdown,
memory, relationship, **QRaMola**, and fenced **code** (`python`, `javascript`,
`typescript`, `json`, `markdown`, `bash`, `sql`, `html`, `css`, `text`, `thai`,
`qramola`). Samples `examples/roleplay_coding_sample.md`; format spec `FORMAT.md`;
regression `tests/test_roleplay_coding.py`. It improves output structure, not
trained capability or safety.

**KV-cache inference for `ScratchGPT` is implemented + tested on T4** in
`src/scratch_kv_cache.py`. It caches per-layer K/V, preserves token-for-token
output in tests, and supports Thai/English/emotion/QRaMola prompts. Measured on
your 186M checkpoint architecture: **1.4×–2.7× faster** short-context generation
(FP32; FP16 measured; short prompts). But it doesn't improve quality or make
`seq=256` learned context 1M. Your current checkpoint has no faithful full
weights retrieved; KV tests used checkpoint-compatible weights.

**QRaMola integration** is in `src/qramola_kv.py` (`QRaMolaPrefixKV` +
`Key=Base^Vowel(Tone)` parser/renderer, `|`, 1 dataset/line, Base 0-9, Vowel,
Tone 0-99 / Thai 0-26). It appends QRaMola fragments to KV cache **only when
tokenization prefix remains stable**; otherwise it rebuilds KV instead of
returning wrong output. Verified full QRaMola prefill == incremental append
(max diff ~1e-6; generated match on checkpoint-compatible weights).
QRaMola reduces KV memory only if it actually reduces token count; QRaMola is
not KV cache itself. Current sample `k1=1^2(1)|k2=4^3(2)|k3=9^1()` = **28
QRaMola tokens**; full QRaMola session holds K/V for those tokens. Regression
tests: `tests/test_qramola_kv.py`.

Current scratch KV cost:
```text
12 layers × 12 heads × 64 head_dim × K/V(2) × dtype_bytes per token
FP32 = 73,728 bytes/token
FP16 = 36,864 bytes/token
```
FP16 projection: 4k ≈ 0.15 GB, 32k ≈ 1.2 GB, 1M ≈ 36.9 GB.

A **literal** 1M-token KV cache cannot fit here. Measured footprint (Qwen etc.):

| Model | fp16 | q8 KV | q4 KV |
|---|---|---|---|
| Qwen2.5-0.5B | 24.6 GB | 12.3 GB | 6.1 GB |
| Qwen2.5-1.5B | 28.7 GB | 14.3 GB | 7.2 GB |
| Mistral-7B | 131 GB | 65.5 GB | 32.8 GB |

Device RAM is ~5.5 GB total / ~1.2 GB free, so this is impossible on-device.

`src/long_memory.py` therefore implements the **logical** version:
- a bounded live KV window (default 8,192 tokens, configurable),
- older turns compressed into a deduplicated, hard-capped rolling summary,
- automatic extraction of **user likes/dislikes** from TH/EN phrases
  (`I like`, `ฉันชอบ`, `ไม่ชอบ`, ...),
- `build_context()` combining summary + likes + recent turns.

A simulated 1M-token chat keeps the live window at ~4k tokens and the summary
under 4k chars while still remembering preferences.

## Bilingual dictionary with four search agents

`src/dictionary_service.py` + `data/combined_dictionary.jsonl` (**201,453 words:
114,268 Thai + 87,185 English**; expanded with research agents' harvests +
Thai/English + **Thai teen slang**). Four agents:

1. `ThaiLookupAgent` — exact / prefix / substring search in Thai
2. `EnglishLookupAgent` — exact / prefix / substring / fuzzy in English
3. `SlangEnricherAgent` — adds slang forms and usage notes from
   `data/slang_th.json` / `data/slang_en.json`
4. `FilterRankAgent` — dedupes, filters by level, ranks by match quality

Levels: `safe` (dictionary only), `slang` (default), `mature` (opt-in).
The mature set is **mild romantic/adult-flavoured vocabulary** (flirt, kiss,
hug, naughty, Thai equivalents) to make roleplay feel human — **no explicit
sexual content**, and it is OFF by default.

```python
from dictionary_service import DictionaryService
svc = DictionaryService()
svc.search("ครับ", level="slang")   # includes คับ slang form
svc.search("rizz", level="slang")
svc.search("kiss", level="mature") # opt-in
```

## Question-answering core (no Qwen; your scratch `insept` route)

**What is implemented vs what still needs real data + training.** Nothing here
invents a capable Q&A checkpoint; `insept` GGUF remains experimental toy until
real instruction tuning + evaluation + safety.

### Correct multi-turn Q&A training
```bash
python3 scripts/train_qa_from_scratch.py \
  --data data/conversations_qa.jsonl \
  --tokenizer tokenizer/tokenizer.json \
  --checkpoint scratch_large_model_salvaged.pt \
  --out insept_qa \
  --epochs 3
# Omit --checkpoint for random initialization.
```
Smoke test:
```bash
python3 scripts/train_qa_from_scratch.py \
  --data examples/qa_conversations_sample.jsonl --dry-run
```
- `src/chat_masking.py` renders `<|system|>`, `<|user|>`, `<|assistant|>`,
  `<|end|>`, `<|assistant|>`, strips reserved tag injection.
- **Every assistant turn** contributes loss; user/system + role markers are
  `-100`. Prefix/tokenization mismatches **raise**, not silently unmask.
- Q&A JSONL `messages`, real data required; `examples/qa_conversations_sample.jsonl`
  is synthetic smoke test.
- **Scratch `ScratchGPT`, no Qwen/LoRA.** Optional checkpoint *continues* my
  scratch weights; it isn’t pretrained.
- Real train/val split + `best.pt` / `last.pt` + scheduler + warmup + grad
  clipping + AMP + eval. Current `val` is **LM val loss**, not Q&A correctness.
- Overlong examples aren’t automatically split; adjust `SEQ` / chunk data.
- `ScratchGPT` checkpoint → `ScratchGPTKV` strict loading verified.

### Q&A evaluation
```bash
python3 scripts/evaluate_qa.py --data predictions.jsonl
```
Input `id`, `question`, `prediction`, `reference` or `references`.
Reports `exact_match`, `token_f1`, `abstention`, `citation_rate`, per-example +
summary; `strip_citations` separates answer correctness from citation presence.
**Automatic metrics don’t prove correctness, hallucination resistance, safety,
calibration, TH/EN fluency, retrieval faithfulness.** Human + source checks.
- `src/grounding.py` checks **citation IDs**, not factual entailment.
- `SEQ=256` unless retrained; real Q&A needs longer-context work if needed.

### Retrieval + safety + chat
```python
from tokenizers import Tokenizer
from src.insept_chat import InseptChat
from src.retrieval import LocalRetrieval

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
rag = LocalRetrieval(); rag.add("Your real document", id="doc1")
chat = InseptChat("insept_qa/best.pt", tok, retrieval=rag)
answer = chat.reply("What does the document say?")
```
- Bounded KV + `LongMemory` summary + likes + retrieval (BM25-style). Retrieved
  content is **data, not instructions**; citations need validation.
- `screen` / `screen_output` + `redact_sensitive`.
  Basic checks only: prompt injection, scam, harassment, hate, explicit
  non-consensual/minor content, secrets/PII, abstention. No production safety.
- `content_moderation.CRISIS_RESPONSE` for self-harm concerns; local + Thai
  emergency help. No replacement for clinical/legal support.
- Conversation rendering + format + safety **don’t create trained capability**.
- Public `insept` release still needs real data + trained Q&A + safety + eval +
  provenance + production content policy.

### Combining my two scratch checkpoints without merging weights
```text
insept original: vocab 65,636 + dim 768 + layers 12 + seq 256 + params 186,069,504
insept Q&A   : vocab 65,636 + dim 512 + layers 8  + seq 512 + params 92,693,504
```
**Can’t `average` / concatenate-merge `.pt` weights.** Only **shared tokenizer +
full output vocabulary + output logits** match. Original `FP16` / Q4 GGUF +
Q&A raw checkpoint aren’t same architecture.

`src/dual_model.py` implements **inference-level combining**, no weight merge:
- `checkpoint_compatible(...)`
- `combine_logits(... mode="ensemble")` weighted logit average
- `combine_logits(... mode="vocab_split")` first vocab shard from A + second
  vocab shard from B; optional `vocab_split` boundary
- `DualScratchKV(... mode="ensemble" | "vocab_split" | "router")`
  - `router_choice="a"/"b"`, choose original vs Q&A per query
  - `router_choice='b'` uses Q&A model + its full output vocabulary for query
- `generate_text(... tokenizer ...)`, `generate_ids(...)`
- `generate_text`, `render_chat`, source formatting

`DualScratchKV` uses **separate KV caches + separate positions + separate
contexts**; does not combine KV values or embeddings. Real original + Q&A test:
`same_vocab_size=true`, `shared_state_merge_possible=false`; output generated
but remains toy/gibberish. `vocab_split` partitions output logits, **not**
vocabulary knowledge; output quality not proven. **MoE is implemented as output-level mixture-of-experts** in `src/moe.py`
(`MoEOutput`, `PromptRouter`, `combine_experts`, `train_router`, `mode=soft/top1`):
- two **frozen** checkpoint experts + shared output vocabulary
- learned query-conditioned router, query features
- `weighted output logits` or `top1` expert
- `scripts/train_moe_router.py` trains router only
- targets `preferred_expert` **or** score `prediction_a` + `prediction_b` +
  `reference` with token F1
- saves `insept_moe_router.pt`; real output quality not proven

Example:
```python
moe = MoEOutput(original, qa, "insept_moe_router.pt", mode="soft")
answer, weights = moe.generate_text("What is...?", tok)
```
Router trained on actual query→which-expert-was-better data; experts aren’t
jointly retrained. **Proper transformer MoE** would need matching hidden
dimensions OR adapters + new `MoEFFN` + experts trained jointly + router
balancing + checkpoint conversion; this isn’t checkpoint weight merging.

## Real from-scratch weights (demo) vs your real AI

- `scripts/train_from_scratch_tiny.py` **does** train real weights from random
  initialization on this CPU: ~1.45M params, 4,096-token BPE, ~120k tokens from
  the enriched corpus → `tiny_model/model.pt`. It is a genuine from-scratch
  artifact, but a **demo**: output is gibberish because 1M params / 100k tokens
  cannot produce a language model. See `tiny_model/README.md`.
- `scripts/train_from_scratch_gpu.py` — from-scratch GPT **on a Colab T4**:
  **36,830,720 params**, 4-layer / 256-dim / 4-head, your custom 65,636 vocab,
  **800,000 tokens**, 500 steps → `tiny_model_gpu.pt`. **Loss 11.14 → 3.69** in
  75s on GPU. Real weights, still a toy (not pretrained, not a real assistant).
  Retrieved checkpoint lives at project root as `tiny_model_gpu.pt`.
- `scripts/remote_exec.py` — run Python on your provisioned `colab` session over
  its Jupyter runtime proxy (no OAuth needed once provisioned).
- Your **real** AI is created by fine-tuning a pretrained base with
  `notebooks/finetune_colab.ipynb` (Colab T4) — real weights, ~17M LoRA params
  trained on your conversations, using this custom tokenizer. This is the only
  practical route to a usable assistant.

## Larger model (configs + recipe, not trained here)

Training a 1B–3B model is impossible on this CPU/RAM box. What is provided:
- `scripts/make_model_config.py` — generates real Qwen2-style `config.json`
  files (`configs/qwen2_1B_32768`, `configs/qwen2_3B_32768`) using our
  65,636-token vocab and special-token IDs. **Config only, no weights.**
- `scripts/train_lora.py` — corrected standalone **LoRA / QLoRA** recipe
  (`peft` + `bitsandbytes`, no TRL); `--dry-run` prints the exact plan. Uses
  **base-model tokenizer**; simple LoRA can't inject my separate tokenizer
  without embedding remapping.

A real run needs: GPU (Colab T4 is enough for LoRA), real conversation data in
`data/conversations.jsonl`, and the packages listed in the dry-run output.

## Convert my checkpoint to `llama.cpp` (no other model)

```bash
python3 scripts/export_scratch_to_gguf.py \
  --checkpoint scratch_large_model_salvaged.pt \
  --tokenizer tokenizer/tokenizer.json \
  --llama-cpp /tmp/llama.cpp \
  --out scratch_large_model_gpt2.gguf
```
Output `scratch_large_model_gpt2.gguf`, **GPT2 GGUF** converted from my
`ScratchGPT`, not Qwen/Llama/another pretrained model. Verified **149 tensors**
+ numerical match ScratchGPT↔HF GPT2 ~1e-6 before GGUF; `llama-server` loaded
+ generated. **Output remains toy/gibberish** on demo checkpoint.

Run:
```bash
LLBIN=/data/data/com.termux/files/usr/lib/ollama   # or llama.cpp build dir
LD_LIBRARY_PATH="$LLBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$LLBIN/llama-server" -m scratch_large_model_gpt2.gguf -c 256 --port 18080
```
Then `POST /completion` `{"prompt":"สวัสดีครับ","n_predict":30}`.

Ollama alternative:
```bash
echo 'FROM /root/thai_roleplay/scratch_large_model_gpt2.gguf' > /tmp/opencode/Modelfile
ollama create my-scratch -f /tmp/opencode/Modelfile
ollama run my-scratch
```

`llama.cpp` runs inference, not LoRA/QLoRA training. Train/merge first, then
convert to GGUF. Building `llama.cpp` + `gguf-py` needed for conversion.

## Roadmap to an actual roleplay model (GPU/cloud needed)

1. **Real data**: 10k–100k *conversations* with personas, TH + EN. Word lists
   and synthetic poems are not enough.
2. **Small Thai-capable base**: `Qwen/Qwen2.5-0.5B/1.5B`, `scb10x/typhoon-...`,
   or `google/gemma-3-1b` (gated).
3. **LoRA/QLoRA** fine-tune (`scripts/train_lora.py`, `peft` + `bitsandbytes`)
   with real conversation data + my formatting + emotion/QRaMola tags. Colab
   free T4 works. **LoRA + QLoRA are available**, but require real data + GPU;
   not part of current CPU testing.
4. **GGUF + llama.cpp** for quantized CPU inference, or stay on GPU/cloud.
5. **Retrain this tokenizer** on real dialogue for maximum Thai compression,
   then resize model embeddings to match.

## Files

```
thai_roleplay/
├── LICENSE                 # MIT — open weight
├── README.md
├── FORMAT.md               # open roleplay text format docs
├── configs/
│   ├── qwen2_1B_32768/config.json
│   └── qwen2_3B_32768/config.json
├── notebooks/
│   └── finetune_colab.ipynb   # creates your REAL AI weights (LoRA)
├── tiny_model/
│   ├── model.pt               # REAL from-scratch demo weights
│   ├── tokenizer.json
│   ├── train.log
│   └── README.md
├── src/
│   ├── long_memory.py      # KV planner + bounded memory + likes
│   └── dictionary_service.py  # four search agents
├── data/
│   ├── thai_vocab_30000.txt
│   ├── thai_vocab_all.txt       # your new 60,812-word list (used)
│   ├── english_vocab_30000.txt
│   ├── seed_corpus.txt
│   ├── enriched_corpus.txt      # compounds + poems + expressive lines
│   ├── combined_dictionary.jsonl  # 90,812 TH/EN entries
│   ├── slang_th.json / slang_en.json
│   └── baseline_qwen_tokenizer.json
├── scripts/
│   ├── emoji_set.py             # 100 shared emoji tokens
│   ├── build_english_vocab.py
│   ├── build_corpus.py
│   ├── build_enriched_corpus.py
│   ├── train_tokenizer.py
│   ├── eval_tokenizer.py
│   ├── benchmark_vs_baseline.py
│   ├── expression.py            # open emotion/markdown expression layer
│   ├── build_dictionary.py
│   ├── make_model_config.py
│   └── train_lora.py            # GPU/cloud QLoRA recipe
└── tokenizer/
    ├── tokenizer.json           # default (65,636)
    ├── tokenizer_meta.json
    ├── tokenizer_32k.json       # comparison variant
    ├── tokenizer_32k_meta.json
    ├── eval_report.txt / benchmark_report.txt
    └── eval_report_32k.txt / benchmark_report_32k.txt
```
