# Thai and Thai+English datasets for insept V4

Catalog of open Hugging Face datasets for the V4 scratch GPT (Thai+English,
sequence length 2048). Each entry was checked against the Hub on
**2026-12-14** using only metadata APIs:

- `https://huggingface.co/api/datasets/<id>` for existence, `cardData.license`,
  `license:` tags, language and size tags;
- `https://datasets-server.huggingface.co/splits?dataset=<id>` for configs/splits;
- `https://datasets-server.huggingface.co/first-rows?...` for the column schema;
- `https://datasets-server.huggingface.co/size?...` for row counts and bytes.

No dataset was downloaded. Config names below are copied from the API output,
never guessed. Row counts are exact viewer counts where available; `~` marks
card/README estimates.

Preset entries live in [`../data/v4_sources.json`](../data/v4_sources.json) and
are consumed by [`../scripts/prepare_v4_data.py`](../scripts/prepare_v4_data.py).
A preset is only added when the schema maps onto one of the converter formats
(`messages`, `instruction`, `alpaca`, `dolly`, `squad`, `plain`).

Load snippets are shown for preset entries and for every slang/dialect entry;
any other record loads as `load_dataset(id[, config], split=split)` with the
config/split listed.

## Summary

| HF id | License | Task | Rows | Preset? |
|---|---|---:|---:|---|
| _Chat / instruction_ | | | | |
| `google/xquad` (`xquad.th`) | CC-BY-SA-4.0 | QA-context | 1,190 | chat/squad |
| `databricks/databricks-dolly-15k` | CC-BY-SA-3.0 | instruction | 15,011 | chat/dolly |
| `openthaigpt/thai-qa-rag-answer-dataset` | Apache-2.0 | QA-context | 9,999 | chat/instruction |
| `openthaigpt/thai-wiki-summary-dataset` | Apache-2.0 | instruct | 3,000 | chat/instruction |
| `openthaigpt/lexitron2_prompt_finetune` | Apache-2.0 | instruct | 124,084 | chat/instruction |
| `pythainlp/han-instruct-dataset-v4.0` | CC-BY-SA-4.0 | chat | 4,377 | chat/messages |
| `pythainlp/thai-idioms-instruction` | CC-BY-3.0 | chat | 1,152 | chat/messages |
| `wannaphong/thai-magpie-qwen3` | CC-BY-3.0 | chat | 456,807 | chat/messages |
| `wannaphong/nrct_instruction_dataset-chat` | CC-BY-3.0 | chat | 5,260 | chat/messages |
| `wannaphong/thai-soda` | CC-BY-3.0 | chat | 10,193 | chat/messages |
| `wannaphong/KhanomTanLLM-Instruct-dataset` | CC-BY-SA-4.0 | chat (multilingual) | 335,092 | chat/messages |
| `Suraponn/thai_instruction_sft` | Apache-2.0 | chat | 131,907 | chat/messages |
| `openthaigpt/thai-qa-multiturn-answer-dataset` | Apache-2.0 | instruct | 11,992 | - |
| `parinzee/seed-free-synthetic-instruct-thai-v1` | MIT | instruct | 5,000 | - |
| `airesearch/WangchanThaiInstruct` | CC-BY-SA-4.0 + per-row NC | instruct | 40,000 | - |
| `airesearch/WangchanX-FLAN-v6.1` | other (custom) | chat | 3,619,450 | - |
| `airesearch/wangchanx-seed-free-synthetic-instruct-thai-120k` | MIT | instruct | 118,898 | - |
| `ThaiLLM/med-app-instruct` | MIT | chat | 1,129,393 | - |
| `matichon/thai-onet-m6-exam` | Apache-2.0 | exam QA | 1,375 | - |
| `pythainlp/oasst2_thai_top1_chat_format` | Apache-2.0 | chat | 167 | - |
| `pythainlp/thai-local-instruction-v2` | CC-BY-4.0 | instruct | 39,829 | - |
| `wannaphong/oasst2_top1_chat_format` | Apache-2.0 | chat (multilingual) | 13,076 | - |
| `wannaphong/thaiwiki-instruction` | CC-BY-SA-3.0 | instruct | 189,272 | - |
| `ThaiSyntheticQA/ThaiQA-v1` | CC-BY-4.0 | chat | 12,668 | - |
| `wannaphong/WanJuanSiLu-Thai-SFT` | CC-BY-4.0 | instruct | 23,000 | - |
| `wannaphong/thai-openbase-instruction` | `cc` (ambiguous) | chat | 10,128 | - |
| `wannaphong/sailor2-sft-stage1-thai` | none | chat | 330,292 | - |
| `pacozaa/ThaiInstruct-chatml` | none | chat | 23,001 | - |
| `pacozaa/thai-instruct` | none | chat | 38,001 | - |
| `Thaweewat/instruct-qa-thai-combined` | none | QA | 41,740 | - |
| `wannaphong/iapp_wiki_qa_squad_oa` | MIT | QA | 5,761 | - |
| `pythainlp/thai-aligninstruct-dataset` | CC-BY-3.0 | instruct | ~1M-10M | - |
| `wannaphong/thai-local-instruction-v1` | none | instruct | 10K-100K | - |
| `wannaphong/Daring-Anteater-chatml` | none | chat (EN) | 10K-100K | - |
| `pythainlp/final_training_set_v1` | none | chat (EN) | 100K-1M | - |
| `airesearch/WangchanThaiMedical` | none | LM (EN medical) | 1M-10M | - |
| _QA with context_ | | | | |
| `pythainlp/thaiqa_squad` (`thaiqa_squad`) | CC-BY-NC-SA-3.0 | QA-context | 4,000 / 74 | - |
| `siamaids/thai-wiki-qa-v1` | CC-BY-NC-SA-4.0 | QA | 5,355 | - |
| `kornwtp/thai-wikiqa-tha-qaretrieval` | CC-BY-NC-SA-3.0 | QA-context | 17,000 | - |
| `wannaphong/iapp_wiki_qa_squad` | none | QA-context | 7,242 | - |
| `parinzee/claq-qa-thai-dataset` | none | QA-context | 16,980 | - |
| `ThaiLLM/med-qas-golden` | none | medical QA | 1K-10K | - |
| _Plain text (LM)_ | | | | |
| `wikimedia/wikipedia` (`20231101.th`) | CC-BY-SA-4.0 (HF card: 3.0+GFDL) | LM | 159,719 | lm/plain |
| `HuggingFaceFW/fineweb-2` (`tha_Thai`) | ODC-BY-1.0 | LM | 35,897,202 | lm/plain |
| `allenai/c4` (`th`) | ODC-BY-1.0 | LM | 840,348 | lm/plain |
| `pythainlp/thai-culturax-clean-dataset` | ODC-BY-1.0 | LM | 818,727 | lm/plain |
| `pythainlp/thai-wiki-dataset-v4` | CC-BY-SA-3.0 | LM | 158,952 | lm/plain |
| `pythainlp/thai_wikipedia_clean_20230101` | CC-BY-SA-3.0 | LM | 1,436,054 | lm/plain |
| `pythainlp/prd_news_30112023` | CC0-1.0 | LM (news) | 242,985 | lm/plain |
| `pythainlp/thaigov-v2-corpus-31032024` | CC0-1.0 | LM (gov) | 44,680 | lm/plain |
| `pythainlp/thai-tnhc2-books` | CC0-1.0 | LM (books) | 353 | lm/plain |
| `pythainlp/thai-it-books` | CC-BY-3.0 | LM (books) | 7 | lm/plain |
| `pythainlp/thai-financial-dataset` | CC-BY-4.0 | LM (finance) | 502,942 | lm/plain |
| `pythainlp/thai-oldbooks` | CC0-1.0 | LM (books) | 75 | lm/plain |
| `pythainlp/thai-constitution-corpus` | CC0-1.0 | LM (law) | 20 | lm/plain |
| `wannaphong/cc100-th` | unknown | LM | 20,422,852 | - |
| `wannaphong/thwiki-20250920-cleaned` | none | LM | 153,428 | - |
| `pythainlp/thai-open-data-text-v1` | none | LM | 21 | - |
| _Slang & regional dialects_ | | | | |
| `JonusNattapong/Thai-Local` | Apache-2.0 | chat (dialects) | 2,000 | chat/messages |
| `pythainlp/thai-local-language-translation-dataset` | CC-BY-SA-4.0 | dialect translate | 15,247 | - |
| `pythainlp/thai-sent-local-v2` | CC-BY-4.0 | dialect classify | 2,034 | - |
| `pythainlp/isan_dict` | CC-BY-NC-SA-3.0 | dictionary (Isan) | 2,139 | - |
| `pythainlp/lanna_dict` | CC-BY-SA-3.0 | dictionary (Lanna) | 1,502 | - |
| `typhoon-ai/thai-dialect-isan-dataset` | Apache-2.0 | ASR (Isan) | 10,487 | - |
| `wannaphong/thai-dialect-isan-dataset` | Apache-2.0 | ASR (Isan) | 10,487 | - |
| `kritsanan/thai-dialect-isan-dataset` | Apache-2.0 | ASR (Isan) | 10,487 | - |
| `ThuraAung1601/scb10x-thai-dialect-isan-dataset-thai-spelling` | Apache-2.0 | ASR (Isan) | 10,487 | - |
| `n-order/Thai-dialect-corpus` | none | ASR (multi-dialect) | 445,747 | - |
| `Thassanawalai/thai-social-slang-dict` | none | slang dict | 18 | - |
| `Thassanawalai/thai-slang-parallel-corpus` | none | slang normalization | 5,000 | - |
| `potsawee/thai_dialect_mcq` | Apache-2.0 | dialect MCQ | 559 | - |
| `Torsahaphat/thai-dialect-eng-v1` | none | dialect translate | 7,218 | - |
| `Torsahaphat/thai-dialect-translated-v3` | none | dialect translate | 11,653 | - |
| `themes12/Lanna-Bible-Text` (`verses`) | CC-BY-ND-4.0 | parallel text | 9,601 | - |
| `huangjianbyte2024/thai_khummuang` | none | ASR (Northern) | 24,543 | - |
| `CMKL/Porjai-Thai-voice-dataset-khummuang` | CC-BY-NC-SA-4.0 | ASR (Northern) | 24,543 | - |
| `CMKL/Porjai-Thai-voice-dataset-korat` | CC-BY-SA-4.0 | ASR (Isan/Korat) | 40,704 | - |
| `CMKL/Porjai-Thai-voice-dataset-pattani` | CC-BY-NC-SA-4.0 | ASR (Pattani Malay) | 39,361 | - |
| `Snppuzzle/LannaUpdateV2` | none | image (Lanna script) | 10K-100K | - |

Preset totals: **26** (13 chat, 13 LM); 3 were already present and kept, 23 were
added. `-` means no preset, either because the schema does not fit a converter
format or because the license is NC/unclear.

## Chat / instruction datasets

### `google/xquad` -- preset
- **Config / split / columns:** `xquad.th` / `validation` / `id`, `context`, `question`, `answers{text, answer_start}`.
- **License:** CC-BY-SA-4.0 (`cardData.license`).
- **Size / language:** 1,190 rows, ~0.34 MB parquet; Thai (12-language XQuAD).
- **Good for:** extractive QA with context, Thai reading comprehension.
- **Provenance:** [deepmind/xquad](https://github.com/deepmind/xquad), XQuAD paper (arXiv 1910.11856), built from SQuAD v1.1 dev.
- **Preset:** `chat/squad` (existing, kept).
```python
load_dataset("google/xquad", "xquad.th", split="validation")
```

### `databricks/databricks-dolly-15k` -- preset
- **Config / split / columns:** `default` / `train` / `instruction`, `context`, `response`, `category`.
- **License:** CC-BY-SA-3.0.
- **Size / language:** 15,011 rows, ~7.6 MB; English.
- **Good for:** instruction following, context-grounded answers, English side of a bilingual mix.
- **Provenance:** Databricks employees, [blog post](https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm); categories follow InstructGPT.
- **Preset:** `chat/dolly` (existing, kept).
```python
load_dataset("databricks/databricks-dolly-15k", split="train")
```

### `openthaigpt/thai-qa-rag-answer-dataset` -- preset
- **Config / split / columns:** `default` / `train` / `input` (question), `instruction` (context), `answer`, `source`, `output`, `__index_level_0__`.
- **License:** Apache-2.0.
- **Size / language:** 9,999 rows, ~15.3 MB; Thai.
- **Good for:** RAG-style QA: context in `instruction`, question in `input`, answer in `output`.
- **Provenance:** card says seed data is [`Thaweewat/instruct-qa-thai-combined`](https://huggingface.co/datasets/Thaweewat/instruct-qa-thai-combined).
- **Preset:** `chat/instruction` (instruction + input + output).
```python
load_dataset("openthaigpt/thai-qa-rag-answer-dataset", split="train")
```

### `openthaigpt/thai-wiki-summary-dataset` -- preset
- **Config / split / columns:** `default` / `train` / `input` (article), `output` (summary), `instruction`.
- **License:** Apache-2.0.
- **Size / language:** 3,000 rows, ~9.6 MB; Thai.
- **Good for:** summarization instruction tuning.
- **Provenance:** card names no upstream source.
- **Preset:** `chat/instruction`.
```python
load_dataset("openthaigpt/thai-wiki-summary-dataset", split="train")
```

### `openthaigpt/lexitron2_prompt_finetune` -- preset
- **Config / split / columns:** `default` / `train` / `instruction`, `output`.
- **License:** Apache-2.0.
- **Size / language:** 124,084 rows, ~14.7 MB; Thai + English.
- **Good for:** dictionary/translation knowledge, short Thai explanations.
- **Provenance:** NECTEC Lexitron 2.0, [opend-portal.nectec.or.th](https://opend-portal.nectec.or.th/dataset/lexitron-2-0).
- **Preset:** `chat/instruction` (no `input` column).
```python
load_dataset("openthaigpt/lexitron2_prompt_finetune", split="train")
```

### `pythainlp/han-instruct-dataset-v4.0` -- preset
- **Config / split / columns:** `default` / `train` / `messages` (list of `{content, role}`).
- **License:** CC-BY-SA-4.0.
- **Size / language:** 4,377 rows, ~2.4 MB; Thai.
- **Good for:** Thai instruction following, chat.
- **Provenance:** PyThaiNLP Han Instruct dataset; card lists Thai Wikipedia Reference desk, justicechannel.org, `pythainlp/final_training_set_v1_enth`, WangChanGLM self-instruct, wannaphong.com, Blognone; [Zenodo 13145164](https://doi.org/10.5281/zenodo.13145164).
- **Preset:** `chat/messages`.
```python
load_dataset("pythainlp/han-instruct-dataset-v4.0", split="train")
```

### `pythainlp/thai-idioms-instruction` -- preset
- **Config / split / columns:** `default` / `train` / `messages`.
- **License:** CC-BY-3.0.
- **Size / language:** 1,152 rows, ~134 KB; Thai.
- **Good for:** Thai idiom explanations, small high-quality chat set.
- **Provenance:** Thai Wiktionary ([th.wiktionary.org](https://th.wiktionary.org/)).
- **Preset:** `chat/messages`.
```python
load_dataset("pythainlp/thai-idioms-instruction", split="train")
```

### `wannaphong/thai-magpie-qwen3` -- preset
- **Config / split / columns:** `default` / `train` / `messages`.
- **License:** CC-BY-3.0.
- **Size / language:** 456,807 rows, ~910 MB; Thai.
- **Good for:** large synthetic Thai chat corpus.
- **Provenance:** card names no upstream source (Magpie-style generation with Qwen3).
- **Preset:** `chat/messages`.
```python
load_dataset("wannaphong/thai-magpie-qwen3", split="train")
```

### `wannaphong/nrct_instruction_dataset-chat` -- preset
- **Config / split / columns:** `default` / `train` / `messages`.
- **License:** CC-BY-3.0.
- **Size / language:** 5,260 rows, ~9.3 MB; Thai.
- **Good for:** Thai instruction following from NRCT data.
- **Provenance:** converted from [`nectec/nrct_instruction_dataset`](https://huggingface.co/datasets/nectec/nrct_instruction_dataset).
- **Preset:** `chat/messages`.
```python
load_dataset("wannaphong/nrct_instruction_dataset-chat", split="train")
```

### `wannaphong/thai-soda` -- preset
- **Config / split / columns:** `default` / `train` / `messages`.
- **License:** CC-BY-3.0.
- **Size / language:** 10,193 rows, ~8.2 MB; Thai.
- **Good for:** social dialogue, everyday conversational Thai.
- **Provenance:** converted from [`allenai/soda`](https://huggingface.co/datasets/allenai/soda).
- **Preset:** `chat/messages`.
```python
load_dataset("wannaphong/thai-soda", split="train")
```

### `wannaphong/KhanomTanLLM-Instruct-dataset` -- preset
- **Config / split / columns:** `default` / `train` / `source`, `messages`.
- **License:** CC-BY-SA-4.0.
- **Size / language:** 335,092 rows, ~395 MB; multilingual (English-heavy, `thai_only` filtering keeps the Thai subset).
- **Good for:** broad instruction/chat coverage; use `thai_only: true`.
- **Provenance:** card names no upstream source per row; `source` column records the upstream dataset (sample: `glaiveai/glaive-code-assistant`).
- **Preset:** `chat/messages`.
```python
load_dataset("wannaphong/KhanomTanLLM-Instruct-dataset", split="train")
```

### `Suraponn/thai_instruction_sft` -- preset
- **Config / split / columns:** `default` / `train` / `Instruction`, `Answer`, `messages`.
- **License:** Apache-2.0.
- **Size / language:** 131,907 rows, ~295 MB; Thai (language tag absent, sample is Thai).
- **Good for:** Thai SFT chat; the `messages` column is already converter-ready.
- **Provenance:** card names no upstream source.
- **Preset:** `chat/messages`.
```python
load_dataset("Suraponn/thai_instruction_sft", split="train")
```

### `openthaigpt/thai-qa-multiturn-answer-dataset` -- no preset
- **Config / split / columns:** `default` / `train` / `instruction`, `output`.
- **License:** Apache-2.0.
- **Size / language:** 11,992 rows, ~4.6 MB; Thai.
- **Good for:** multi-turn QA; **but** `instruction` is a JSON string of turns (`[{"human": ...}]`), not plain text.
- **Preset:** no - converter would put the raw JSON into the user turn.

### `parinzee/seed-free-synthetic-instruct-thai-v1` -- no preset
- **Config / split / columns:** `default` / `train` / `instruction`, `input`, `output`, `type`, `context_length`.
- **License:** MIT.
- **Size / language:** 5,000 rows, ~5.9 MB; Thai.
- **Good for:** synthetic Thai instruction tuning (ACL SRW 2024 paper).
- **Provenance:** "Seed-Free Synthetic Data Generation Framework for Instruction-Tuning LLMs: A Case Study in Thai", [ACL SRW 2024](https://aclanthology.org/2024.acl-srw.50/), [github.com/parinzee/seed-free-synthetic-instruct](https://github.com/parinzee/seed-free-synthetic-instruct).
- **Preset:** no - schema fits `instruction`, but ~24% of the first 100 `input` values are the literal string `"None"`, which the converter would append to the prompt. Add after normalizing `"None"` to empty.

### `airesearch/WangchanThaiInstruct` -- no preset
- **Config / split / columns:** `default` / `train` and `test` (also a `paper` config) / `ID`, `Domain`, `Instruction`, `Input`, `Output`, `Tags`, `Task_type`, `License`.
- **License:** cardData `cc-by-sa-4.0`, **but the card says rows carry different licenses and the sample row is `cc-by-nc-4.0`**. Treat as mixed, NC for some rows.
- **Size / language:** 40,000 rows (32,207 train / 7,793 test), ~128 MB; Thai.
- **Good for:** culture-aware, multi-domain Thai instruction evaluation (paper subset).
- **Provenance:** WangchanThaiInstruct (EMNLP'25), [arXiv 2508.15239](https://arxiv.org/abs/2508.15239), [github.com/pumetu/wangchanthai-instruct](https://github.com/pumetu/wangchanthai-instruct).
- **Preset:** no - capitalized column names (`Instruction`, `Input`, `Output`) do not match the converter, and per-row licenses are mixed/NC.

### `airesearch/WangchanX-FLAN-v6.1` -- no preset
- **Config / split / columns:** `default` / `train` / `messages`, `prompt`, `source`, `task`, `domain`, `license`.
- **License:** `other` (custom `LICENSE` file linked from the card).
- **Size / language:** 3,619,450 rows, ~5.7 GB; language tag absent (multilingual, includes Thai).
- **Good for:** large FLAN-style instruction mixture; the `messages` column fits the converter.
- **Provenance:** FLAN-like Dataset Creator, [github.com/vistec-AI/WangchanX/tree/datasets](https://github.com/vistec-AI/WangchanX/tree/datasets).
- **Preset:** no - custom/unclear license (per-row `license` column varies).

### `airesearch/wangchanx-seed-free-synthetic-instruct-thai-120k` -- no preset
- **Config / split / columns:** `default` / `train` / `instruction`, `context`, `output`, `type`, `context_length`, `rating`, `qc_rationale`.
- **License:** MIT.
- **Size / language:** 118,898 rows, ~239 MB; Thai + English.
- **Good for:** context-grounded instruction tuning (QA, summarization).
- **Provenance:** card names no upstream source; WangchanX family.
- **Preset:** no - uses `context`/`output`, which no converter format accepts (`dolly` needs `response`, `instruction` needs `input`).

### `ThaiLLM/med-app-instruct` -- no preset
- **Config / split / columns:** `default` / `qwen3_5_27b`, `qwen3_5_plus`, `claude_4_6_sonnet` (no `train` split) / `conversations` (JSON **string**), `tool_name`.
- **License:** MIT.
- **Size / language:** 1,129,393 rows total (~376k per split), ~2.7 GB; Thai + English.
- **Good for:** medical tool-use/chat SFT.
- **Provenance:** ThaiLLM/med-facts, med-articles, med-qas-synthetic, and `kunato/typhoon-s-instruct-post-training` (card).
- **Preset:** no - no `messages` column (JSON string) and no train split.

### `matichon/thai-onet-m6-exam` -- no preset
- **Config / split / columns:** `default` / `train` and `test` (plus `english`, `math`, `science`, `social`, `thai` configs) / `year`, `"no"`, `instruction`, `input`, `result`, `isAnswerable`, `isMultipleChoice`, `isSingleChoiceSolution`.
- **License:** Apache-2.0.
- **Size / language:** 1,375 rows (940 train / 435 test), ~0.65 MB; Thai + English.
- **Good for:** Thai school-exam QA (M6 O-Net).
- **Provenance:** Thai National Institute of Educational Testing Service (NIETS), [niets.or.th](https://www.niets.or.th/th/catalog/view/630).
- **Preset:** no - answer column is `result`, not `output`/`response`; odd quoted column name `"no"`.

### `pythainlp/oasst2_thai_top1_chat_format` -- no preset
- **Config / split / columns:** `default` / `train` / `conversation`, `langs`.
- **License:** Apache-2.0.
- **Size / language:** 167 rows, ~97 KB; Thai.
- **Good for:** small human-written chat set.
- **Provenance:** OASST2.
- **Preset:** no - column is `conversation`, not `messages`; very small.

### `pythainlp/thai-local-instruction-v2` -- no preset
- **Config / split / columns:** `default` / `train` / `inputs`, `targets`.
- **License:** CC-BY-4.0.
- **Size / language:** 39,829 rows, ~5 MB; Thai.
- **Good for:** Thai local-language/dialect instruction.
- **Preset:** no - `inputs`/`targets` do not match `instruction`/`output`.

### `wannaphong/oasst2_top1_chat_format` -- no preset
- **Config / split / columns:** `default` / `train` / `conversation`, `langs`.
- **License:** Apache-2.0.
- **Size / language:** 13,076 rows, ~13 MB; multilingual (not Thai-only).
- **Good for:** multilingual chat, but the sample is Spanish.
- **Provenance:** OASST2.
- **Preset:** no - `conversation` column; multilingual.

### `wannaphong/thaiwiki-instruction` -- no preset
- **Config / split / columns:** `default` / `train` / `q`, `a`, `topic`.
- **License:** CC-BY-SA-3.0.
- **Size / language:** 189,272 rows, ~97 MB; Thai.
- **Good for:** Thai Wikipedia-grounded instruction/Q&A.
- **Preset:** no - `q`/`a` do not match `instruction`/`output`.

### `ThaiSyntheticQA/ThaiQA-v1` -- no preset
- **Config / split / columns:** `default` / `train` / `id`, `topic`, `question`, `answer`.
- **License:** CC-BY-4.0.
- **Size / language:** 12,668 rows, ~18 MB; Thai.
- **Good for:** open Q&A pairs.
- **Preset:** no - `question`/`answer` schema is not one of the converter formats.

### `wannaphong/WanJuanSiLu-Thai-SFT` -- no preset
- **Config / split / columns:** `default` / `train` / `type`, `prompt`, `completion`, `labels`, `track_id`, `language`, `domain`.
- **License:** CC-BY-4.0.
- **Size / language:** 23,000 rows, ~9.8 MB; Thai.
- **Good for:** SFT with a `language` field.
- **Provenance:** WanJuanSiLu corpus (card).
- **Preset:** no - `prompt`/`completion`, not `instruction`/`output`.

### `wannaphong/thai-openbase-instruction` -- no preset
- **Config / split / columns:** `default` / `train` / `messages`.
- **License:** `cc` (unspecified CC variant - unclear).
- **Size / language:** 10,128 rows, ~5.6 MB; Thai.
- **Good for:** Thai open-data instruction chat.
- **Provenance:** openbase.in.th (card).
- **Preset:** no - schema fits, but the license is ambiguous.

### `wannaphong/sailor2-sft-stage1-thai` -- no preset
- **Config / split / columns:** `default` / `train` / `prompt_id`, `messages`, `language`, `category`, `mapped_category`, `ppl`, `reward`, ... ranks.
- **License:** none declared.
- **Size / language:** 330,292 rows, ~643 MB; Thai subset of a multilingual SFT set (`language: tha`).
- **Good for:** chat SFT.
- **Preset:** no - no license metadata.

### `pacozaa/ThaiInstruct-chatml` -- no preset
- **Config / split / columns:** `default` / `train` / `text` (ChatML string), `origin`.
- **License:** none declared.
- **Size / language:** 23,001 rows, ~34 MB; Thai.
- **Good for:** chat if you parse ChatML.
- **Provenance:** `origin` column says `WangchanThaiInstruct`.
- **Preset:** no - no `messages` column, no license.

### `pacozaa/thai-instruct` -- no preset
- **Config / split / columns:** `default` / `train` / `conversations`, `origin`.
- **License:** none declared.
- **Size / language:** 38,001 rows, ~41 MB; Thai.
- **Good for:** chat.
- **Provenance:** `origin` sample is `alpaca_thai`.
- **Preset:** no - `conversations`, not `messages`; no license.

### `Thaweewat/instruct-qa-thai-combined` -- no preset
- **Config / split / columns:** `default` / `train` / `instruction`, `input`, `answer`, `source`, `__index_level_0__`.
- **License:** none declared.
- **Size / language:** 41,740 rows, ~17 MB; Thai.
- **Good for:** Thai QA mixture (upstream of `openthaigpt/thai-qa-rag-answer-dataset`).
- **Provenance:** `source` column (sample: `xquad`).
- **Preset:** no - `answer` instead of `output`, and no license.

### `wannaphong/iapp_wiki_qa_squad_oa` -- no preset
- **Config / split / columns:** `default` / `train` / `INSTRUCTION`, `RESPONSE`, `SOURCE`.
- **License:** MIT.
- **Size / language:** 5,761 rows, ~437 KB; Thai.
- **Good for:** short Thai Wikipedia QA.
- **Provenance:** `SOURCE` column says `wikipedia`.
- **Preset:** no - capitalized columns and no `output`.

### `pythainlp/thai-aligninstruct-dataset` -- no preset
- **Config / split / columns:** `default` / `th2en`, `en2th`, `mtinstruct_th2en`, `mtinstruct_en2th` / `id`, `q`, `a`.
- **License:** CC-BY-3.0.
- **Size / language:** size tag `1M<n<10M`; Thai + English.
- **Good for:** translation/alignment instruction.
- **Preset:** no - `q`/`a` schema.

### `wannaphong/thai-local-instruction-v1` -- no preset
- **Config / split / columns:** `default` / `train` / `inputs`, `targets`.
- **License:** none declared.
- **Size / language:** size tag `10K<n<100K`; Thai.
- **Good for:** local-language instruction (predecessor of the PyThaiNLP v2 set).
- **Preset:** no - schema and no license.

### `wannaphong/Daring-Anteater-chatml` -- no preset
- **Config / split / columns:** `default` / `train` / `conversations`, `mask`, `system`, `dataset`.
- **License:** none declared.
- **Size / language:** size tag `10K<n<100K`; mostly English.
- **Good for:** English chat mix.
- **Provenance:** Daring-Anteater (card `dataset` column).
- **Preset:** no - English-heavy, `conversations` column, no license.

### `pythainlp/final_training_set_v1` -- no preset
- **Config / split / columns:** `default` / `train`, `test` / `text`, `metadata`, `nb_token`.
- **License:** none declared.
- **Size / language:** size tag `100K<n<1M`; English.
- **Good for:** legacy SFT source (not Thai).
- **Provenance:** `metadata.source` values such as `unified_chip2`, `infil_dbpedia`.
- **Preset:** no - English, no license, text is already templated.

### `airesearch/WangchanThaiMedical` -- no preset
- **Config / split / columns:** `default` / `train` / `text`, `meta`, `clean_text`, `id`, `clean_by_whitespace`.
- **License:** none declared.
- **Size / language:** size tag `1M<n<10M`; English medical text (`meta.pile_set_name` = `PubMed Central`).
- **Good for:** English medical LM, not Thai.
- **Preset:** no - no license, not Thai.

## QA with context

### `pythainlp/thaiqa_squad` -- no preset
- **Config / split / columns:** `thaiqa_squad` / `train` (4,000), `validation` (74) / `question_id`, `article_id`, `context`, `question`, `answers` (sequence of `{answer, answer_begin_position, answer_end_position}`).
- **License:** CC-BY-NC-SA-3.0 (non-commercial).
- **Size / language:** 4,074 rows, ~48.6 MB; Thai.
- **Good for:** extractive QA with context.
- **Provenance:** NECTEC ThaiQA corpus ([aiforthai.in.th](https://aiforthai.in.th/corpus.php)), adapted to SQuAD by PyThaiNLP ([github.com/PyThaiNLP/thaiqa_squad](https://github.com/PyThaiNLP/thaiqa_squad)).
- **Verification note:** datasets-server returns 501 (loading-script dataset); config/splits/columns read from `thaiqa_squad.py` and the card's `dataset_info`.
- **Preset:** no - NC license, and `answers` is a list of structs, not the `{text: [...]}` dict the `squad` converter expects.

### `siamaids/thai-wiki-qa-v1` -- no preset
- **Config / split / columns:** `default` / `train` / `id`, `content` (question), `label` (list of answers), `ranking_label` (article ids).
- **License:** CC-BY-NC-SA-4.0 (non-commercial).
- **Size / language:** 5,355 rows (card), ~1.2 MB arrow; Thai.
- **Good for:** RAG evaluation with verified source articles.
- **Provenance:** generated from the ThaiWiki subset of `pythainlp/thai-wiki-dataset-v4` with DeepSeek/KIMI validation (card).
- **Verification note:** datasets-server returns 501; schema read from `dataset_info.json` and the card.
- **Preset:** no - NC, and there is no context column (only article ids).

### `kornwtp/thai-wikiqa-tha-qaretrieval` -- no preset
- **Config / split / columns:** `default` / `train` / `question_id`, `question_type`, `question`, `context`, `answer`, `answer_begin_position`, `answer_end_position`.
- **License:** CC-BY-NC-SA-3.0 (non-commercial).
- **Size / language:** 17,000 rows, ~38 MB; Thai.
- **Good for:** QA retrieval/reading comprehension.
- **Provenance:** card references [aiforthai.in.th](https://aiforthai.in.th/).
- **Preset:** no - NC, and `answer` is a string rather than an `answers{text}` dict.

### `wannaphong/iapp_wiki_qa_squad` -- no preset
- **Config / split / columns:** `default` / `train` (5,761), `validation` (742), `test` (739) / `question_id`, `article_id`, `title`, `context`, `question`, `answers{text, answer_start, answer_end}`.
- **License:** none declared.
- **Size / language:** 7,242 rows, ~2.8 MB; Thai.
- **Good for:** SQuAD-style QA with context; schema fits `squad`.
- **Preset:** no - no license metadata.

### `parinzee/claq-qa-thai-dataset` -- no preset
- **Config / split / columns:** `default` / `train` / `id`, `question`, `context`, `answers{text, answer_start, answer_end}`, `source`, and many `*_aug` question variants + `dis_*` columns.
- **License:** none declared.
- **Size / language:** 16,980 rows, ~35 MB; Thai + English.
- **Good for:** QA with context and paraphrase/augmentation variants; core schema fits `squad`.
- **Provenance:** `source` column (sample: `iapp`).
- **Preset:** no - no license metadata.

### `ThaiLLM/med-qas-golden` -- no preset
- **Config / split / columns:** `default` / `val`, `test`, `rejected` / `question`, `answer{annotator1, annotator2, synthetic}`, `facts`, `difficulty`.
- **License:** none declared.
- **Size / language:** size tag `n<1K`; Thai.
- **Good for:** medical QA evaluation.
- **Provenance:** ThaiLLM medical data (med-facts / med-qas family).
- **Preset:** no - no train split, nested annotation struct, no license.

## Plain Thai text for LM

### `wikimedia/wikipedia` -- preset
- **Config / split / columns:** `20231101.th` / `train` / `id`, `url`, `title`, `text`.
- **License:** cardData/tags say `cc-by-sa-3.0` + `gfdl`; the preset says CC-BY-SA-4.0 because Wikimedia's own dump licensing page states text is GFDL + CC BY-SA 4.0. Keep both in mind.
- **Size / language:** 159,719 rows, ~372 MB parquet; Thai.
- **Good for:** clean encyclopedic Thai LM text.
- **Provenance:** Wikipedia dumps, [dumps.wikimedia.org](https://dumps.wikimedia.org/).
- **Preset:** `lm/plain` (`text`, existing, kept).
```python
load_dataset("wikimedia/wikipedia", "20231101.th", split="train")
```

### `HuggingFaceFW/fineweb-2` -- preset
- **Config / split / columns:** `tha_Thai` / `train` (35,897,202) and `test` (24,037) / `text`, `id`, `dump`, `url`, `date`, `file_path`, `language`, `language_score`, `language_script`, `minhash_cluster_size`, `top_langs`.
- **License:** ODC-BY-1.0.
- **Size / language:** ~35.9M train rows, ~75 GB parquet (all splits); Thai.
- **Good for:** large, filtered Thai web pretraining text.
- **Provenance:** FineWeb2 paper, [arXiv 2506.20920](https://arxiv.org/abs/2506.20920), [github.com/huggingface/fineweb-2](https://github.com/huggingface/fineweb-2).
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("HuggingFaceFW/fineweb-2", "tha_Thai", split="train")
```

### `allenai/c4` -- preset
- **Config / split / columns:** `th` / `train` (840,348), `validation` (15,344) / `text`, `timestamp`, `url`.
- **License:** ODC-BY-1.0.
- **Size / language:** 855,692 rows, ~1.9 GB parquet; Thai subset of a multilingual corpus.
- **Good for:** Common Crawl Thai web text; noisy, use the Thai-ratio filter.
- **Provenance:** C4 paper, [arXiv 1910.10683](https://arxiv.org/abs/1910.10683), based on Common Crawl.
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("allenai/c4", "th", split="train")
```

### `pythainlp/thai-culturax-clean-dataset` -- preset
- **Config / split / columns:** `default` / `train` / `meta{src, source, url, timestamp}`, `text`.
- **License:** ODC-BY-1.0.
- **Size / language:** 818,727 rows, ~2 GB parquet; Thai.
- **Good for:** cleaned web text (CulturaX Thai, filtered).
- **Provenance:** Thai subset of [`uonlp/CulturaX`](https://huggingface.co/datasets/uonlp/CulturaX) (mC4 + OSCAR); cleaning at [github.com/wannaphong/thai-filter-website](https://github.com/wannaphong/thai-filter-website).
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("pythainlp/thai-culturax-clean-dataset", split="train")
```

### `pythainlp/thai-wiki-dataset-v4` -- preset
- **Config / split / columns:** `default` / `train` / `id`, `revid`, `url`, `title`, `text`, `source`.
- **License:** CC-BY-SA-3.0.
- **Size / language:** 158,952 rows, ~342 MB; Thai.
- **Good for:** Thai Wikipedia with revision/url provenance.
- **Provenance:** Thai Wikipedia dump (`source` = `thwiki`).
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("pythainlp/thai-wiki-dataset-v4", split="train")
```

### `pythainlp/thai_wikipedia_clean_20230101` -- preset
- **Config / split / columns:** `default` / `train` / `text`.
- **License:** CC-BY-SA-3.0.
- **Size / language:** 1,436,054 rows, ~261 MB; Thai.
- **Good for:** older, cleaned Wikipedia dump (2023-01-01).
- **Provenance:** Thai Wikipedia dump.
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("pythainlp/thai_wikipedia_clean_20230101", split="train")
```

### `pythainlp/prd_news_30112023` -- preset
- **Config / split / columns:** `default` / `train` / `NewsTitle`, `Detail`, `NewsDate`, `Region`, `Province`, `Department`, `Link_News`, `__index_level_0__`.
- **License:** CC0-1.0.
- **Size / language:** 242,985 rows, ~390 MB; Thai.
- **Good for:** government news Thai text; `text_key` is `Detail`.
- **Provenance:** Government Public Relations Department via GDC Open Data (card lists gdcatalog.go.th dataset links).
- **Preset:** `lm/plain` (`text_key: Detail`).
```python
load_dataset("pythainlp/prd_news_30112023", split="train")
```

### `pythainlp/thaigov-v2-corpus-31032024` -- preset
- **Config / split / columns:** `default` / `train` / `title`, `context`, `raw`, `url`.
- **License:** CC0-1.0.
- **Size / language:** 44,680 rows, ~248 MB; Thai.
- **Good for:** official government prose; `text_key` is `raw` (`context` is also usable).
- **Provenance:** [thaigov.go.th](https://www.thaigov.go.th), [github.com/PyThaiNLP/thaigov-v2-corpus](https://github.com/PyThaiNLP/thaigov-v2-corpus).
- **Preset:** `lm/plain` (`text_key: raw`).
```python
load_dataset("pythainlp/thaigov-v2-corpus-31032024", split="train")
```

### `pythainlp/thai-tnhc2-books` -- preset
- **Config / split / columns:** `default` / `train` / `id`, `book`, `author`, `text`.
- **License:** CC0-1.0.
- **Size / language:** 353 rows, ~83 MB; Thai (long books).
- **Good for:** literary/book Thai text.
- **Provenance:** TNHC2 corpus, Chulalongkorn University Arts ([arts.chula.ac.th/chulaseal/tnhc2](https://www.arts.chula.ac.th/chulaseal/tnhc2/)); [Zenodo 10783421](https://doi.org/10.5281/zenodo.10783421).
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("pythainlp/thai-tnhc2-books", split="train")
```

### `pythainlp/thai-it-books` -- preset
- **Config / split / columns:** `default` / `train` / `title`, `text`, `src`, `license`.
- **License:** CC-BY-3.0 (per-row `license` says CC-BY 4.0).
- **Size / language:** 7 rows, ~0.5 MB; Thai.
- **Good for:** technical Thai books.
- **Provenance:** `src` column (sample: [guopai.github.io](https://guopai.github.io)).
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("pythainlp/thai-it-books", split="train")
```

### `pythainlp/thai-financial-dataset` -- preset
- **Config / split / columns:** `default` / `train` / `text`, `meta{license, src, subset}`.
- **License:** CC-BY-4.0.
- **Size / language:** 502,942 rows, ~1.7 GB; Thai.
- **Good for:** financial news/domain Thai text.
- **Provenance:** cleaned [`airesearch/CMDF_VISTEC`](https://huggingface.co/datasets/airesearch/CMDF_VISTEC) (card).
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("pythainlp/thai-financial-dataset", split="train")
```

### `pythainlp/thai-oldbooks` -- preset
- **Config / split / columns:** `default` / `train` / `author`, `book`, `text`.
- **License:** CC0-1.0.
- **Size / language:** 75 rows, ~35 MB; Thai (long books).
- **Good for:** classical Thai literature.
- **Preset:** `lm/plain` (`text`).
```python
load_dataset("pythainlp/thai-oldbooks", split="train")
```

### `pythainlp/thai-constitution-corpus` -- preset
- **Config / split / columns:** `default` / `train` / `name`, `txt`.
- **License:** CC0-1.0.
- **Size / language:** 20 rows, ~1.1 MB; Thai.
- **Good for:** legal Thai text; `text_key` is `txt`.
- **Provenance:** Thai constitutions (row `name`).
- **Preset:** `lm/plain` (`text_key: txt`).
```python
load_dataset("pythainlp/thai-constitution-corpus", split="train")
```

### `wannaphong/cc100-th` -- no preset
- **Config / split / columns:** `default` / `train` / `text`.
- **License:** `unknown`.
- **Size / language:** 20,422,852 rows, ~2 GB; Thai.
- **Good for:** large web text, but the license is unknown.
- **Provenance:** CC100.
- **Preset:** no - unknown license.

### `wannaphong/thwiki-20250920-cleaned` -- no preset
- **Config / split / columns:** `default` / `train` / `id`, `revid`, `url`, `title`, `text`.
- **License:** none declared.
- **Size / language:** 153,428 rows, ~322 MB; Thai.
- **Good for:** recent Thai Wikipedia dump.
- **Provenance:** Thai Wikipedia (2025-09-20 dump).
- **Preset:** no - no license metadata (the Wikimedia dump itself is CC BY-SA + GFDL, but the card does not say so).

### `pythainlp/thai-open-data-text-v1` -- no preset
- **Config / split / columns:** `default` / `train` / `text`, `meta`.
- **License:** none on the card; per-row `meta.license` says `CC-BY`.
- **Size / language:** 21 rows, ~0.6 MB; Thai.
- **Good for:** Thai government open-data text.
- **Provenance:** data.go.th (per-row `meta.url`).
- **Preset:** no - card has no license metadata and it is tiny.

## Slang & regional dialects

Added scope: Thai slang/colloquial text and regional dialects (Northern Thai /
กำเมือง / Kam Mueang, Isan / อีสาน, Southern Thai / ปักษ์ใต้, and Thai-Malay /
มลายูปัตตานี). All entries below were verified with the same API-only method on
2026-12-14.

**Script notes:** Isan, Korat, Southern Thai and Pattani Malay transcripts are
written in **Thai script** unless noted. Northern Thai appears in both **Tai Tham
(Lanna script)** and **Thai script**. No Yawi/Jawi-script text dataset was found
on the Hub in these searches. No Romanization-only dialect corpus was found
either; the closest are the `ipa` field in `pythainlp/lanna_dict` and the English
translations in `Torsahaphat/*`.

**License flags:** `CC-BY-NC-*` = non-commercial; `CC-BY-ND-*` = no derivatives
(do not mix into training without legal review); `none` = no license declared.

### Slang

#### `Thassanawalai/thai-social-slang-dict`
- **Config / split / columns:** `default` / `train` / `slang`, `formal`.
- **License:** none declared.
- **Size / language:** 18 rows, ~1.6 KB; Thai.
- **Good for:** tiny slang -> formal-word mapping.
- **Preset:** no - schema is a two-column dictionary, no converter format.
```python
load_dataset("Thassanawalai/thai-social-slang-dict", split="train")
```

#### `Thassanawalai/thai-slang-parallel-corpus`
- **Config / split / columns:** `default` / `train` / `noisy_text`, `formal_text`.
- **License:** none declared.
- **Size / language:** 5,000 rows, ~249 KB; Thai.
- **Good for:** slang/colloquial normalization, spelling-noise cleanup.
- **Preset:** no - `noisy_text`/`formal_text` schema and no license.
```python
load_dataset("Thassanawalai/thai-slang-parallel-corpus", split="train")
```

The repo's own `data/slang_th.json` / `slang_th_additions.json` remain the
curated slang source; these two Hub datasets are supplementary.

### Isan / อีสาน

#### `pythainlp/isan_dict`
- **Config / split / columns:** `default` / `train` / `word`, `meaning`, `province`, `sentence_example{sentence, translated}`.
- **License:** CC-BY-NC-SA-3.0 (non-commercial).
- **Size / language:** 2,139 rows, ~424 KB; Isan + Thai.
- **Good for:** Isan lexicon, word meaning, province variation.
- **Provenance:** isan.clubs.chula.ac.th (CC BY-NC-SA) per the card.
- **Preset:** no - dictionary schema; NC.
```python
load_dataset("pythainlp/isan_dict", split="train")
```

#### `typhoon-ai/thai-dialect-isan-dataset`
- **Config / split / columns:** `default` / `train` (9,987), `test` (500) / `id`, `audio`, `raw`, `thai_spelling`, `isan_spelling`, `name`, `district`, `province`, `age`, `gender`, `question_id`, `question`, `duration`.
- **License:** Hub tag Apache-2.0; card body says CC-BY-4.0 (re-check).
- **Size / language:** 10,487 rows, ~8.8 GB parquet (audio); Isan, Thai script.
- **Good for:** Isan ASR and Thai-standard-spelling pairs; useful as a text source only if you stream the text columns.
- **Provenance:** OpenTyphoon / SCB10X Isan speech corpus (card).
- **Preset:** no - audio column dominates the payload; not a text-only source.
```python
load_dataset("typhoon-ai/thai-dialect-isan-dataset", split="train")
```

#### `wannaphong/thai-dialect-isan-dataset`
- **Config / split / columns:** `default` / `train`, `test` / identical schema to `typhoon-ai/thai-dialect-isan-dataset`.
- **License:** Apache-2.0.
- **Size / language:** 10,487 rows, ~8.8 GB; Isan, Thai script.
- **Good for:** mirror of the same Isan speech corpus.
- **Preset:** no - audio payload.
```python
load_dataset("wannaphong/thai-dialect-isan-dataset", split="train")
```

#### `kritsanan/thai-dialect-isan-dataset`
- **Config / split / columns:** `default` / `train`, `test` / identical schema to the Isan corpora above.
- **License:** Apache-2.0.
- **Size / language:** 10,487 rows, ~8.8 GB; Isan, Thai script.
- **Good for:** another mirror; pick one, not all three.
- **Preset:** no - audio payload.
```python
load_dataset("kritsanan/thai-dialect-isan-dataset", split="train")
```

#### `ThuraAung1601/scb10x-thai-dialect-isan-dataset-thai-spelling`
- **Config / split / columns:** `default` / `train` (9,987), `test` (500) / `audio`, `text`.
- **License:** Apache-2.0.
- **Size / language:** 10,487 rows, ~8.8 GB; Isan transcript in Thai script.
- **Good for:** Isan text if you only read `text`; derived from the SCB10X Isan corpus.
- **Preset:** no - audio payload.
```python
load_dataset("ThuraAung1601/scb10x-thai-dialect-isan-dataset-thai-spelling", split="train")
```

#### `Isan4056/isan-dataset`
- **Config / split / columns:** not verifiable - datasets-server returns 501 and the card declares no license.
- **Preset:** no - excluded until the schema/license can be confirmed.

Cross-references: `pythainlp/thai-sent-local-v2` (Isan sentence classification
targets), `pythainlp/thai-local-instruction-v2` and
`wannaphong/thai-local-instruction-v1` (local-dialect instruction pairs, already
listed above).

### Northern Thai / Kam Mueang / กำเมือง

#### `pythainlp/lanna_dict`
- **Config / split / columns:** `default` / `train` / `word`, `thai_words`, `ipa`, `meaning{list_meaning, pos}`.
- **License:** CC-BY-SA-3.0.
- **Size / language:** 1,502 rows, ~87 KB; Northern Thai, **Tai Tham (Lanna) script** in `word` with Thai-script equivalents in `thai_words`.
- **Good for:** Lanna-script lexicon and Thai-script normalization.
- **Provenance:** Thai Wiktionary (card).
- **Preset:** no - dictionary schema; Tai Tham script.
```python
load_dataset("pythainlp/lanna_dict", split="train")
```

#### `themes12/Lanna-Bible-Text`
- **Config / split / columns:** `verses` / `train` / `verse_id`, `book_id`, `book_order`, `testament`, `book_name_en`, `book_title_taitham`, `book_title_thai`, `chapter`, `verse`, `text_taitham`, `text_thai`, `usfm_taitham`, `usfm_thai` (also a `documents` config).
- **License:** CC-BY-ND-4.0 (NoDerivatives - flag).
- **Size / language:** 9,601 verse rows, ~3.4 MB; Northern Thai (`nod`) + Thai, in both Tai Tham and Thai script.
- **Good for:** parallel Tai Tham <-> Thai-script text, but ND restricts derivative works.
- **Provenance:** Wycliffe Thai Foundation / Northern Thai Scripture Portal (card).
- **Preset:** no - ND license.
```python
load_dataset("themes12/Lanna-Bible-Text", "verses", split="train")
```

#### `huangjianbyte2024/thai_khummuang`
- **Config / split / columns:** `default` / `train` / `audio`, `transcription`.
- **License:** none declared.
- **Size / language:** 24,543 rows, ~3.4 GB; Northern Thai, Thai script.
- **Good for:** Khum Mueang ASR.
- **Preset:** no - audio payload and no license.
```python
load_dataset("huangjianbyte2024/thai_khummuang", split="train")
```

#### `CMKL/Porjai-Thai-voice-dataset-khummuang`
- **Config / split / columns:** `default` / `train` / `audio`, `sentence`, `thai_sentence`, `dialect_type`, `utterance`.
- **License:** CC-BY-NC-SA-4.0 (non-commercial).
- **Size / language:** 24,543 rows, ~365 MB; Northern Thai, Thai script (`sentence` is dialect, `thai_sentence` is the central-Thai rendering).
- **Good for:** speech translation/ASR pairs; NC.
- **Provenance:** Porjai Thai voice corpus, CMKL University ([cmkl.ac.th/research/porjai](https://www.cmkl.ac.th/research/porjai)).
- **Preset:** no - audio payload; NC.
```python
load_dataset("CMKL/Porjai-Thai-voice-dataset-khummuang", split="train")
```

#### `Snppuzzle/LannaUpdateV2`
- **Config / split / columns:** `default` / `train`, `test`, `validation` / `image`, `label` (Lanna character class), `filename`.
- **License:** none declared.
- **Size / language:** size tag `10K<n<100K`; Lanna-script character images.
- **Good for:** OCR of Lanna script, not text-LM pretraining.
- **Preset:** no - image classification dataset.

### Southern Thai / ปักษ์ใต้

#### `potsawee/thai_dialect_mcq`
- **Config / split / columns:** `default` / `train` / `source`, `type`, `dialect`, `central`, `options`, `answer_id`.
- **License:** Apache-2.0.
- **Size / language:** 559 rows, ~37 KB; Thai dialects, Thai script.
- **Good for:** multiple-choice dialect identification/understanding (examples include `southern`).
- **Provenance:** `source` column (sample: sanook.com).
- **Preset:** no - MCQ schema.
```python
load_dataset("potsawee/thai_dialect_mcq", split="train")
```

No Southern-Thai-specific text corpus was found beyond this MCQ set and the
multi-dialect sets below. `JonusNattapong/Thai-Local` includes a `ใต้` region.

### Pattani Malay / มลายูปัตตานี

#### `n-order/Thai-dialect-corpus`
- **Config / split / columns:** `default` / `central_train`, `central_test`, `khummuang_train`, `khummuang_test`, `korat_train`, `korat_test`, `pattani_train`, `pattani_test` / `utterance`, `sentence`, `audio`, `thai_sentence`, `dialect_type`.
- **License:** none declared.
- **Size / language:** 445,747 rows, ~8.9 GB; Central Thai, Northern, Korat/Isan, Pattani Malay; Thai script.
- **Good for:** multi-dialect ASR/translation; the `pattani_*` splits cover Malay in Thai script.
- **Provenance:** card names no source; related to the SLSCU Thai dialect corpus.
- **Preset:** no - audio payload and no license.
```python
load_dataset("n-order/Thai-dialect-corpus", split="pattani_train")
```

#### `CMKL/Porjai-Thai-voice-dataset-pattani`
- **Config / split / columns:** `default` / `train` / `audio`, `sentence`, `thai_sentence`, `dialect_type`, `utterance`.
- **License:** CC-BY-NC-SA-4.0 (non-commercial).
- **Size / language:** 39,361 rows, ~446 MB; Pattani Malay, Thai script (sample `ยูวา แบะนอนิห` -> `ขาย ยังไง`).
- **Good for:** speech translation/ASR pairs; NC.
- **Provenance:** Porjai corpus, CMKL University.
- **Preset:** no - audio payload; NC.
```python
load_dataset("CMKL/Porjai-Thai-voice-dataset-pattani", split="train")
```

No Yawi/Jawi text dataset was found. Thai-Malay text is therefore limited to
Thai-script transcripts and the `มลายูปัตตานี` region in
`JonusNattapong/Thai-Local`.

### Multi-dialect, translation and chat

#### `JonusNattapong/Thai-Local` -- preset
- **Config / split / columns:** `default` / `train` (1,800), `validation` (200) / `id`, `region`, `messages` (also a `clean` config: 157 train / 70 validation).
- **License:** Apache-2.0.
- **Size / language:** 2,000 rows, ~106 KB (default); Thai dialects (Isan, Kam Mueang, Southern, Korat, Eastern, Phu Thai, Surin Khmer, Pattani Malay) with a Thai system prompt.
- **Good for:** dialect-aware chat/instruction; the only dialect dataset whose schema fits a converter format.
- **Provenance:** card is self-contained (no upstream source named); `region` column labels the dialect.
- **Preset:** `chat/messages`.
```python
load_dataset("JonusNattapong/Thai-Local", split="train")
```

#### `pythainlp/thai-local-language-translation-dataset`
- **Config / split / columns:** `default` / `train` / `Unnamed: 0`, `sentence` (dialect), `thai_sentence` (standard Thai), `dialect`.
- **License:** CC-BY-SA-4.0.
- **Size / language:** 15,247 rows, ~1.2 MB; Isan/Korat, Pattani, Khum Mueang etc.; Thai script.
- **Good for:** dialect -> central Thai normalization.
- **Provenance:** Thai Dialect Corpus (SLSCU, [github.com/SLSCU/thai-dialect-corpus](https://github.com/SLSCU/thai-dialect-corpus)); [Zenodo 13283454](https://doi.org/10.5281/zenodo.13283454).
- **Preset:** no - `sentence`/`thai_sentence` is not an instruction format (using `plain` would lose the standard-Thai pair).
```python
load_dataset("pythainlp/thai-local-language-translation-dataset", split="train")
```

#### `pythainlp/thai-sent-local-v2`
- **Config / split / columns:** `default` / `train` / `inputs`, `targets`.
- **License:** CC-BY-4.0.
- **Size / language:** 2,034 rows, ~329 KB; Thai dialects, Thai script.
- **Good for:** dialect classification/identification prompts.
- **Provenance:** Thai Wiktionary (Khum Mueang), isan.clubs.chula.ac.th (Isan), and the translation dataset above (Korat/Pattani/Khum Mueang) per the card.
- **Preset:** no - `inputs`/`targets` schema.
```python
load_dataset("pythainlp/thai-sent-local-v2", split="train")
```

#### `Torsahaphat/thai-dialect-eng-v1`
- **Config / split / columns:** `default` / `train` / `Unnamed: 0`, `sentence`, `thai_sentence`, `dialect`, `english_sentence`, `translation_source`.
- **License:** none declared.
- **Size / language:** 7,218 rows, ~724 KB; Thai dialects + English, Thai script.
- **Good for:** dialect -> Thai -> English triples (machine-translated English).
- **Preset:** no - no license; multi-text schema.
```python
load_dataset("Torsahaphat/thai-dialect-eng-v1", split="train")
```

#### `Torsahaphat/thai-dialect-translated-v3`
- **Config / split / columns:** `default` / `train` / `Unnamed: 0`, `sentence`, `thai_sentence`, `dialect`, `english_sentence`.
- **License:** none declared.
- **Size / language:** 11,653 rows, ~1.3 MB; Thai dialects + English, Thai script.
- **Good for:** larger version of the above.
- **Preset:** no - no license.
```python
load_dataset("Torsahaphat/thai-dialect-translated-v3", split="train")
```

#### `CMKL/Porjai-Thai-voice-dataset-korat`
- **Config / split / columns:** `default` / `train` / `audio`, `sentence`, `thai_sentence`, `dialect_type`, `utterance`.
- **License:** CC-BY-SA-4.0.
- **Size / language:** 40,704 rows, ~509 MB; Korat/Isan, Thai script.
- **Good for:** ASR/translation pairs; permissive relative to the other Porjai subsets.
- **Provenance:** Porjai corpus, CMKL University.
- **Preset:** no - audio payload.
```python
load_dataset("CMKL/Porjai-Thai-voice-dataset-korat", split="train")
```

## Not verifiable (gated)

These repos exist but the datasets-server returned 401 without an account, so
config/split/columns could not be confirmed. They are **not** in the catalog or
the presets.

| HF id | License tag | Note |
|---|---|---|
| `uonlp/CulturaX` (`th`) | none | gated (`auto`); use `pythainlp/thai-culturax-clean-dataset` instead |
| `oscar-corpus/OSCAR-2301` (`th`) | CC0-1.0 | gated (`manual`) |
| `siamaids/Magpie-DPO-Thai-76K` | none | gated (`manual`) |
| `siamaids/SiamAI_AutoIF` | Apache-2.0 | gated (`manual`) |
| `pythainlp/han-instruct-dataset` | unknown | 401; `han-instruct-dataset-v4.0` is the verified accessible version |

## Notes

- **Verification date:** 2026-12-14. Counts and licenses change; re-run the API
  checks before relying on them.
- **Licenses must be re-checked before release.** The `license` field in
  `v4_sources.json` is only recorded in the manifest; it is not enforced by the
  converter.
- **Non-commercial (do not mix into a commercial release without review):**
  `pythainlp/thaiqa_squad` (CC-BY-NC-SA-3.0), `siamaids/thai-wiki-qa-v1`
  (CC-BY-NC-SA-4.0), `kornwtp/thai-wikiqa-tha-qaretrieval` (CC-BY-NC-SA-3.0),
  `pythainlp/isan_dict` (CC-BY-NC-SA-3.0),
  `CMKL/Porjai-Thai-voice-dataset-khummuang` and
  `CMKL/Porjai-Thai-voice-dataset-pattani` (CC-BY-NC-SA-4.0).
  No NC dataset was added to the presets.
- **No-derivatives:** `themes12/Lanna-Bible-Text` is CC-BY-ND-4.0. Do not use it
  to train a model without legal review.
- **Dialect text is mostly ASR transcripts.** Most Isan/Northern/Pattani entries
  carry an `audio` column, so streaming them downloads gigabytes for a few
  thousand text rows. They are documented as text sources but not preset.
  `JonusNattapong/Thai-Local` is the only dialect chat preset.
- **Isan mirror license discrepancy:** the Isan speech corpus is tagged
  Apache-2.0 on the Hub, but the `typhoon-ai` card body says CC-BY-4.0. Re-check
  before using any Isan transcript.
- **Script coverage:** Isan/Korat/Southern/Pattani entries are in Thai script;
  Northern Thai is split between Tai Tham (Lanna) and Thai script. No
  Yawi/Jawi-script text dataset was found.
- **Unclear or mixed licenses:** `airesearch/WangchanX-FLAN-v6.1` (`other`,
  custom LICENSE), `airesearch/WangchanThaiInstruct` (aggregate CC-BY-SA-4.0 but
  per-row licenses include CC-BY-NC-4.0), `wannaphong/thai-openbase-instruction`
  (`cc`, variant unspecified), `wannaphong/cc100-th` (`unknown`). Several repos
  declare no license at all: `wannaphong/thwiki-20250920-cleaned`,
  `wannaphong/sailor2-sft-stage1-thai`, `pacozaa/ThaiInstruct-chatml`,
  `pacozaa/thai-instruct`, `Thaweewat/instruct-qa-thai-combined`,
  `wannaphong/iapp_wiki_qa_squad`, `parinzee/claq-qa-thai-dataset`,
  `ThaiLLM/med-qas-golden`, `wannaphong/thai-local-instruction-v1`,
  `wannaphong/Daring-Anteater-chatml`, `pythainlp/final_training_set_v1`,
  `airesearch/WangchanThaiMedical`, `pythainlp/thai-open-data-text-v1`.
- **Wikipedia license discrepancy:** the HF card tags `cc-by-sa-3.0` + `gfdl`,
  while Wikimedia's dump licensing page states text is GFDL + CC BY-SA 4.0. The
  existing preset keeps `CC-BY-SA-4.0`.
- **Converter fit:** formats are `messages` (needs a real `messages` list),
  `instruction`/`alpaca` (`instruction`, optional `input`, `output`), `dolly`
  (`instruction`, optional `context`, `response`), `squad` (`context`,
  `question`, `answers.text`) and `plain` (`text_key`). Capitalized column names
  (`Instruction`, `Output`, ...) do not match and were not forced.
- **LM ordering:** `prepare_v4_data.py` stops LM collection at the global
  `--max-lm-chars`, so sources at the end of the LM list are only reached with a
  larger cap or after reordering.
- **Presets are metadata-validated, not dry-run yet.** No dataset was downloaded
  in this pass; run `python3 scripts/prepare_v4_data.py --dry-run` on Colab
  before a real build.
