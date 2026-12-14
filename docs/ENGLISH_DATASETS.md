# English datasets for V4

English (and English-dominant) data sources for the Insept V4 scratch GPT: Thai + English, sequence length 2048. Thai sources live in `docs/THAI_DATASETS.md`; this file only covers English.

Every dataset below was checked on the Hugging Face Hub on **2026-12-14**:

- `https://huggingface.co/api/datasets/<id>` for repo metadata, `cardData.license` and `license:` tags,
- `https://datasets-server.huggingface.co/splits?dataset=<id>` for config/split names,
- `https://datasets-server.huggingface.co/first-rows?dataset=<id>&config=<cfg>&split=<split>` for columns and sample rows.

Where the datasets-server viewer is unavailable (HTTP 501), the columns and split sizes were taken from the dataset card's `dataset_info` / "Data Fields" section and are marked **[card]**. Nothing was downloaded in full, no training was run.

Presets are written to `data/v4_sources_en.json` using the same schema as `data/v4_sources.json`. `format` is one of `messages` (a `messages` column exists), `instruction`, `alpaca`, `dolly`, `squad` or `plain`. All English sources set `thai_only: false`; LM presets set `min_thai_ratio: 0.0`.

All snippets assume:

```python
from datasets import load_dataset
```

## Summary

| id | license | task | rows | preset? |
|---|---|---|---|---|
| databricks/databricks-dolly-15k | CC-BY-SA-3.0 | chat | 15,011 | existing (chat) |
| HuggingFaceH4/ultrachat_200k | MIT | chat | 207,865 (train_sft) | yes (chat) |
| yahma/alpaca-cleaned | CC-BY-4.0 | chat | 51,760 | yes (chat) |
| HuggingFaceH4/ultrafeedback_binarized | MIT | chat | 61,135 (train_sft) | yes (chat) |
| allenai/tulu-3-sft-mixture | ODC-BY-1.0 | chat | 100K–1M | no |
| Open-Orca/OpenOrca | MIT | chat | 1M–10M | no |
| tatsu-lab/alpaca | CC-BY-NC-4.0 | chat | 10K–100K | no |
| vicgalle/alpaca-gpt4 | CC-BY-NC-4.0 | chat | 10K–100K | no |
| HuggingFaceTB/smoltalk | Mixed / unclear | chat | 1M–10M | no |
| OpenAssistant/oasst1 | Apache-2.0 | chat | 84,437 + 4,401 | no |
| Anthropic/hh-rlhf | MIT | chat | 160,800 + 8,552 | no |
| nvidia/HelpSteer2 | CC-BY-4.0 | chat | 10K–100K | no |
| glaiveai/glaive-function-calling-v2 | Apache-2.0 | chat | 100K–1M | no |
| teknium/OpenHermes-2.5 | None / unclear | chat | 1M–10M | no |
| rajpurkar/squad_v2 | CC-BY-SA-4.0 | QA | 130,319 + 11,873 | yes (chat) |
| google/xquad | CC-BY-SA-4.0 | QA | 1,190 (en validation) | yes (chat) |
| allenai/quoref | CC-BY-4.0 | QA | 19,399 + 2,418 | yes (chat) |
| hotpotqa/hotpot_qa | CC-BY-SA-4.0 | QA | 90,447 + 7,405 | no |
| google-research-datasets/natural_questions | CC-BY-SA-3.0 | QA | 7,830 validation (+ train) | no |
| allenai/sciq | CC-BY-NC-3.0 | QA | 13,679 | no |
| stanfordnlp/coqa | Other | QA | 7,699 | no |
| google/boolq | CC-BY-SA-3.0 | QA | 12,697 | no |
| allenai/ropes | CC-BY-4.0 | QA | 14,322 | no |
| microsoft/ms_marco | None / unclear | QA | 1,112,939 (v2.1) | no |
| wikimedia/wikipedia | CC-BY-SA-3.0 (+ GFDL) | LM | 6,407,814 (en) | yes (lm) |
| HuggingFaceFW/fineweb | ODC-BY-1.0 | LM | 14,868,862 (sample-10BT) | yes (lm) |
| HuggingFaceFW/fineweb-edu | ODC-BY-1.0 | LM | 9,672,101 (sample-10BT) | yes (lm) |
| allenai/c4 | ODC-BY-1.0 | LM | 2,207,027 (en train) | yes (lm) |
| Skylion007/openwebtext | CC0-1.0 | LM | 8,013,769 | yes (lm) |
| deepmind/pg19 | Apache-2.0 | LM | 28,602 + 50 + 100 | yes (lm) |
| webis/tldr-17 | CC-BY-4.0 | LM (Reddit) | 3,848,330 | yes (lm) |
| Salesforce/wikitext | CC-BY-SA-3.0 (+ GFDL) | LM | 1,801,350 (103-raw train) | no |
| roneneldan/TinyStories | CDLA-Sharing-1.0 | LM | 2,119,719 + 21,990 | no |
| monology/pile-uncopyrighted | Other | LM | 100M–1B | no |
| manu/project_gutenberg | None / unclear | LM | 10K–100K | no |
| georgiyozhegov/urbandictionary | CC-BY-SA-4.0 | slang | 152,941 | yes (lm) |
| LM-Lexicon/Slang | MIT | slang | 507,636 | yes (lm) |
| daspartho/urban_dictionary | None | slang | 73,405 | no |
| MLBtrio/genz-slang-dataset | None | slang | 1,779 | no |
| jesscusi/english-slang | None | slang | <1K | no |
| tasksource/idioms-nli | None | slang | 23,719 | no |
| manupinasco/idioms_urban_dic | None | slang | <1K | no |
| anupamaditya/genz-slang-instruction-dataset | Apache-2.0 | slang | 1K–10K | no |
| Programmer-RD-AI/genz-slang-pairs-1k | CC-BY-4.0 | slang | 1K–10K | no |
| Gooogr/pie_idioms | CC-BY-4.0 | slang | 10K–100K | no |
| cardiffnlp/tweet_eval | Unknown | slang | 200,785 | no |
| SocialGrep/one-million-reddit-jokes | CC-BY-4.0 | slang | 1,000,000 | no |

## 1. Chat / instruction

### databricks/databricks-dolly-15k (already used)
- **Config / split:** `default` / `train`
- **Columns:** `instruction`, `context`, `response`, `category`
- **License:** CC-BY-SA-3.0
- **Size:** 15,011 rows
- **Language variant:** English
- **Good for:** short single-turn instructions with optional context; already in the preset file as `dolly-en`. Validated again on 2026-12-14 (metadata, splits, first rows). Not duplicated.
- **Preset:** existing (`chat`, `format: dolly`)
```python
ds = load_dataset("databricks/databricks-dolly-15k", split="train")
```

### HuggingFaceH4/ultrachat_200k
- **Config / split:** `default` / `train_sft` (also `test_sft`, `train_gen`, `test_gen`)
- **Columns:** `prompt`, `prompt_id`, `messages` (list of `{role, content}`)
- **License:** MIT
- **Size:** 207,865 rows in `train_sft`; 515,311 rows in total
- **Language variant:** English
- **Good for:** multi-turn chat SFT already in `messages` form. The best large, clean English chat source here.
- **Preset:** yes (`chat`, `format: messages`)
```python
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
```

### yahma/alpaca-cleaned
- **Config / split:** `default` / `train`
- **Columns:** `instruction`, `input`, `output`
- **License:** CC-BY-4.0
- **Size:** 51,760 rows
- **Language variant:** English
- **Good for:** short single-turn instruction following; a permissively licensed cleanup of Alpaca. Prefer this over the non-commercial Alpaca variants.
- **Preset:** yes (`chat`, `format: instruction`)
```python
ds = load_dataset("yahma/alpaca-cleaned", split="train")
```

### HuggingFaceH4/ultrafeedback_binarized
- **Config / split:** `default` / `train_sft` (also `train_prefs`, `test_sft`, `test_prefs`, `train_gen`, `test_gen`)
- **Columns:** `prompt`, `prompt_id`, `chosen`, `rejected`, `messages`, `score_chosen`, `score_rejected`
- **License:** MIT
- **Size:** 61,135 rows in `train_sft`
- **Language variant:** English
- **Good for:** SFT plus preference pairs from UltraFeedback; the `messages` column is directly usable for chat SFT, `chosen`/`rejected` can feed a later preference stage.
- **Preset:** yes (`chat`, `format: messages`)
```python
ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_sft")
```

### allenai/tulu-3-sft-mixture
- **Config / split:** `default` / `train`
- **Columns:** `id`, `messages`, `source`
- **License:** ODC-BY-1.0
- **Size:** 100K–1M rows (Hub size tag)
- **Language variant:** Multilingual (70+ languages, including Thai); treat as mixed-language
- **Good for:** broad, well-curated SFT mixture. Because it contains Thai, coordinate with the Thai list before adding it to avoid double-counting.
- **Preset:** no (multilingual overlap with the Thai pipeline, even though the schema fits)
```python
ds = load_dataset("allenai/tulu-3-sft-mixture", split="train")
```

### Open-Orca/OpenOrca
- **Config / split:** `default` / `train`
- **Columns:** `id`, `system_prompt`, `question`, `response` **[card: "Data Fields"]**
- **License:** MIT (README)
- **Size:** 1M–10M rows (Hub size tag)
- **Language variant:** English
- **Good for:** large FLAN-derived instruction set augmented with GPT-3.5/GPT-4 answers. The schema (`question`/`response`, no `instruction`/`output`) does not fit the preset formats, and the viewer is unavailable (501).
- **Preset:** no (schema mismatch)
```python
ds = load_dataset("Open-Orca/OpenOrca", split="train")
```

### tatsu-lab/alpaca
- **Config / split:** `default` / `train`
- **Columns:** `instruction`, `input`, `output`, `text`
- **License:** CC-BY-NC-4.0 (non-commercial)
- **Size:** 10K–100K rows (Hub size tag)
- **Language variant:** English
- **Good for:** the classic Alpaca instruction set. Non-commercial; use `yahma/alpaca-cleaned` (CC-BY-4.0) for training instead.
- **Preset:** no (non-commercial; duplicate of the cleaned version)
```python
ds = load_dataset("tatsu-lab/alpaca", split="train")
```

### vicgalle/alpaca-gpt4
- **Config / split:** `default` / `train`
- **Columns:** `instruction`, `input`, `output`, `text`
- **License:** CC-BY-NC-4.0 (non-commercial)
- **Size:** 10K–100K rows (Hub size tag)
- **Language variant:** English
- **Good for:** Alpaca prompts answered by GPT-4, useful as a quality reference. Non-commercial.
- **Preset:** no (non-commercial)
```python
ds = load_dataset("vicgalle/alpaca-gpt4", split="train")
```

### HuggingFaceTB/smoltalk
- **Config / split:** `all` / `train` (one config per sub-dataset; 14 configs in total)
- **Columns:** `messages`, `source`
- **License:** Mixed / unclear. No license field on the Hub; the card says the new Smol subsets are Apache-2.0 and that bundled public datasets keep their original licenses.
- **Size:** 1M–10M rows (Hub size tag)
- **Language variant:** English
- **Good for:** a convenient SFT blend. The aggregate license is not clear enough for a preset.
- **Preset:** no (mixed/unclear aggregate license)
```python
ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train")
```

### OpenAssistant/oasst1
- **Config / split:** `default` / `train` (also `validation`)
- **Columns:** `message_id`, `parent_id`, `user_id`, `created_date`, `text`, `role`, `lang`, `review_count`, `review_result`, `deleted`, `rank`, `synthetic`, `model_name`, `detoxify`, `message_tree_id`, `tree_state`, `emojis`, `labels`
- **License:** Apache-2.0
- **Size:** 84,437 train + 4,401 validation
- **Language variant:** Multilingual, large English portion
- **Good for:** human-written assistant conversations. It is a message tree, not a `messages` list, so it needs reconstruction before use.
- **Preset:** no (tree schema does not fit)
```python
ds = load_dataset("OpenAssistant/oasst1", split="train")
```

### Anthropic/hh-rlhf
- **Config / split:** `default` / `train` (also `test`)
- **Columns:** `chosen`, `rejected`
- **License:** MIT
- **Size:** 160,800 train + 8,552 test
- **Language variant:** English
- **Good for:** helpfulness/harmlessness preference pairs in `\n\nHuman:` / `\n\nAssistant:` text. Needs parsing into messages.
- **Preset:** no (no messages/instruction columns)
```python
ds = load_dataset("Anthropic/hh-rlhf", split="train")
```

### nvidia/HelpSteer2
- **Config / split:** `default` / `train` (also `validation`)
- **Columns:** `prompt`, `response`, `helpfulness`, `correctness`, `coherence`, `complexity`, `verbosity`
- **License:** CC-BY-4.0
- **Size:** 10K–100K rows (Hub size tag)
- **Language variant:** English
- **Good for:** high-quality responses with multi-aspect human ratings; good for reward modelling or filtering. `prompt`/`response` does not match a preset format.
- **Preset:** no (schema mismatch)
```python
ds = load_dataset("nvidia/HelpSteer2", split="train")
```

### glaiveai/glaive-function-calling-v2
- **Config / split:** `default` / `train`
- **Columns:** `system`, `chat`
- **License:** Apache-2.0
- **Size:** 100K–1M rows (Hub size tag)
- **Language variant:** English
- **Good for:** function-calling / tool-use dialogue. The `chat` field is one role-tagged string, not a `messages` list.
- **Preset:** no (schema mismatch)
```python
ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
```

### teknium/OpenHermes-2.5
- **Config / split:** `default` / `train`
- **Columns:** `id`, `title`, `topic`, `language`, `model`, `conversations`, `avatarUrl`, `custom_instruction`, `system_prompt`, `views`, `category`, `idx`, `model_name`, `source`, `skip_prompt_formatting`, `hash`
- **License:** None / unclear (no license tag)
- **Size:** 1M–10M rows (Hub size tag)
- **Language variant:** English
- **Good for:** large ShareGPT-style chat collection. `conversations` uses `from`/`value` objects, so it needs conversion; no license is a blocker for release.
- **Preset:** no (schema mismatch and no license)
```python
ds = load_dataset("teknium/OpenHermes-2.5", split="train")
```

## 2. QA with context (SQuAD-like)

### rajpurkar/squad_v2
- **Config / split:** `squad_v2` / `train` (also `validation`)
- **Columns:** `id`, `title`, `context`, `question`, `answers` (`{text, answer_start}`)
- **License:** CC-BY-SA-4.0
- **Size:** 130,319 train + 11,873 validation
- **Language variant:** English
- **Good for:** extractive QA with unanswerable questions; fits the `squad` converter exactly (unanswerable rows are skipped because `answers.text` is empty).
- **Preset:** yes (`chat`, `format: squad`)
```python
ds = load_dataset("rajpurkar/squad_v2", "squad_v2", split="train")
```

### google/xquad
- **Config / split:** `xquad.en` / `validation`
- **Columns:** `id`, `context`, `question`, `answers` (`{text, answer_start}`)
- **License:** CC-BY-SA-4.0
- **Size:** 1,190 rows in the English config (14,280 across all languages)
- **Language variant:** English config of a multilingual SQuAD translation set
- **Good for:** the same QA task as the Thai `xquad.th` preset already in use; small and clean.
- **Preset:** yes (`chat`, `format: squad`)
```python
ds = load_dataset("google/xquad", "xquad.en", split="validation")
```

### allenai/quoref
- **Config / split:** `default` / `train` (also `validation`)
- **Columns:** `id`, `question`, `context`, `title`, `url`, `answers` (`{answer_start, text}`) **[card]**
- **License:** CC-BY-4.0
- **Size:** 19,399 train + 2,418 validation **[card]**
- **Language variant:** English
- **Good for:** coreference-heavy QA over Wikipedia paragraphs; fits the `squad` converter. The datasets-server viewer returns 501, so config, columns and sizes come from the dataset card.
- **Preset:** yes (`chat`, `format: squad`)
```python
ds = load_dataset("allenai/quoref", split="train")
```

### hotpotqa/hotpot_qa
- **Config / split:** `distractor` / `train` (also `distractor/validation`, `fullwiki/train`, `fullwiki/validation`, `fullwiki/test`)
- **Columns:** `id`, `question`, `answer`, `type`, `level`, `supporting_facts`, `context`
- **License:** CC-BY-SA-4.0
- **Size:** 90,447 train + 7,405 validation (`distractor`)
- **Language variant:** English
- **Good for:** multi-hop QA. `context` is a dict of parallel `title`/`sentences` lists, not a string, so the `squad` converter cannot consume it without preprocessing.
- **Preset:** no (context schema does not fit)
```python
ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
```

### google-research-datasets/natural_questions
- **Config / split:** `default` / `train` (also `validation`; a `dev` config with `validation`)
- **Columns:** `id`, `document` (`html`, `title`, `tokens`, `url`), `question` (`text`, `tokens`), `long_answer_candidates`, `annotations`
- **License:** CC-BY-SA-3.0
- **Size:** 7,830 validation rows confirmed; the `train` split exists but the viewer did not return its row count
- **Language variant:** English
- **Good for:** realistic web-passage QA with long HTML documents. Needs HTML-to-text and answer extraction; not a preset.
- **Preset:** no (schema does not fit)
```python
ds = load_dataset("google-research-datasets/natural_questions", split="validation")
```

### allenai/sciq
- **Config / split:** `default` / `train` (also `validation`, `test`)
- **Columns:** `question`, `distractor3`, `distractor1`, `distractor2`, `correct_answer`, `support`
- **License:** CC-BY-NC-3.0 (non-commercial)
- **Size:** 11,679 train + 1,000 validation + 1,000 test
- **Language variant:** English
- **Good for:** science multiple-choice QA with a supporting sentence. No `context` + `answers` dict; non-commercial.
- **Preset:** no (schema mismatch and non-commercial)
```python
ds = load_dataset("allenai/sciq", split="train")
```

### stanfordnlp/coqa
- **Config / split:** `default` / `train` (also `validation`)
- **Columns:** `source`, `story`, `questions`, `answers`
- **License:** Other (non-SPDX license)
- **Size:** 7,199 train + 500 validation
- **Language variant:** English
- **Good for:** conversational QA over a story. Questions/answers are lists, and the license is not a standard permissive one.
- **Preset:** no (schema and license)
```python
ds = load_dataset("stanfordnlp/coqa", split="train")
```

### google/boolq
- **Config / split:** `default` / `train` (also `validation`)
- **Columns:** `question`, `answer`, `passage`
- **License:** CC-BY-SA-3.0
- **Size:** 9,427 train + 3,270 validation
- **Language variant:** English
- **Good for:** boolean reading comprehension. The answer is a boolean, not an answer span.
- **Preset:** no (schema mismatch)
```python
ds = load_dataset("google/boolq", split="train")
```

### allenai/ropes
- **Config / split:** `plain_text` / `train` (also `validation`, `test`)
- **Columns:** `id`, `background`, `situation`, `question`, `answers`
- **License:** CC-BY-4.0
- **Size:** 10,924 train + 1,688 validation + 1,710 test
- **Language variant:** English
- **Good for:** QA that requires combining background with a situation. No plain `context` field; would need concatenation.
- **Preset:** no (schema mismatch)
```python
ds = load_dataset("allenai/ropes", "plain_text", split="train")
```

### microsoft/ms_marco
- **Config / split:** `v2.1` / `train` (also `validation`, `test`; `v1.1` exists)
- **Columns:** `answers`, `passages`, `query`, `query_id`, `query_type`, `wellFormedAnswers`
- **License:** None / unclear (no license tag; the card's licensing section says "More Information Needed")
- **Size:** 808,731 train + 101,093 validation + 101,092 test (v2.1)
- **Language variant:** English
- **Good for:** passage ranking and retrieval-augmented QA. `passages` is a dict of parallel lists; unclear license.
- **Preset:** no (schema mismatch and unclear license)
```python
ds = load_dataset("microsoft/ms_marco", "v2.1", split="train")
```

## 3. Plain English text for LM

### wikimedia/wikipedia
- **Config / split:** `20231101.en` / `train`
- **Columns:** `id`, `url`, `title`, `text`
- **License:** CC-BY-SA-3.0 and GFDL (Hub `cardData.license`); re-check Wikipedia's current terms before release
- **Size:** 6,407,814 rows in the English config
- **Language variant:** English Wikipedia
- **Good for:** clean, encyclopedic English. Best used with deduplication against downstream eval sets.
- **Preset:** yes (`lm`, `text_key: text`)
```python
ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")
```

### HuggingFaceFW/fineweb
- **Config / split:** `sample-10BT` / `train` (the repo also has per-crawl configs plus `default`)
- **Columns:** `text`, `id`, `dump`, `url`, `date`, `file_path`, `language`, `language_score`, `token_count`
- **License:** ODC-BY-1.0
- **Size:** 14,868,862 rows in `sample-10BT`
- **Language variant:** English
- **Good for:** large, filtered Common Crawl English. The 10BT sample keeps disk use bounded while the script streams.
- **Preset:** yes (`lm`, `text_key: text`)
```python
ds = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train")
```

### HuggingFaceFW/fineweb-edu
- **Config / split:** `sample-10BT` / `train`
- **Columns:** `text`, `id`, `dump`, `url`, `file_path`, `language`, `language_score`, `token_count`, `score`, `int_score`
- **License:** ODC-BY-1.0
- **Size:** 9,672,101 rows in `sample-10BT`
- **Language variant:** English
- **Good for:** educationally filtered web text; higher quality per token than raw FineWeb, lower diversity.
- **Preset:** yes (`lm`, `text_key: text`)
```python
ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train")
```

### allenai/c4
- **Config / split:** `en` / `train` (also `validation`)
- **Columns:** `text`, `timestamp`, `url`
- **License:** ODC-BY-1.0
- **Size:** 2,207,027 train + 364,608 validation (en)
- **Language variant:** English config of the multilingual C4
- **Good for:** the classic cleaned Common Crawl baseline; useful for a controlled comparison with FineWeb.
- **Preset:** yes (`lm`, `text_key: text`)
```python
ds = load_dataset("allenai/c4", "en", split="train")
```

### Skylion007/openwebtext
- **Config / split:** `plain_text` / `train`
- **Columns:** `text`
- **License:** CC0-1.0 (Hub tag for the compilation; upstream pages keep their own rights)
- **Size:** 8,013,769 rows
- **Language variant:** English
- **Good for:** an older, well-known Reddit-link web corpus. Smaller and less filtered than FineWeb.
- **Preset:** yes (`lm`, `text_key: text`)
```python
ds = load_dataset("Skylion007/openwebtext", "plain_text", split="train")
```

### deepmind/pg19
- **Config / split:** `default` / `train` (also `validation`, `test`)
- **Columns:** `short_book_title`, `publication_date`, `url`, `text` **[card]**
- **License:** Apache-2.0
- **Size:** 28,602 train + 50 validation + 100 test; ~11.5 GB **[card]**
- **Language variant:** English (Project Gutenberg books)
- **Good for:** long-form English and long-context training at sequence length 2048. The viewer is unavailable (501); columns and sizes come from the dataset card.
- **Preset:** yes (`lm`, `text_key: text`)
```python
ds = load_dataset("deepmind/pg19", split="train")
```

### webis/tldr-17
- **Config / split:** `default` / `train`
- **Columns:** `author`, `body`, `normalizedBody`, `subreddit`, `subreddit_id`, `id`, `content`, `summary` **[card]**
- **License:** CC-BY-4.0
- **Size:** 3,848,330 rows; ~18.9 GB **[card]**
- **Language variant:** English, Reddit register (informal, internet language)
- **Good:** colloquial/internet English at scale; `content` is the post text and `summary` gives a ready-made summarization pair later. User-generated content: dedupe and filter NSFW/PII. Viewer unavailable (501); schema from the card.
- **Preset:** yes (`lm`, `text_key: content`)
```python
ds = load_dataset("webis/tldr-17", split="train")
```

### Salesforce/wikitext
- **Config / split:** `wikitext-103-raw-v1` / `train` (also `validation`, `test`; `wikitext-2-raw-v1` exists)
- **Columns:** `text`
- **License:** CC-BY-SA-3.0 and GFDL
- **Size:** 1,801,350 train + 3,760 validation + 4,358 test
- **Language variant:** English Wikipedia
- **Good for:** a small, clean LM benchmark subset; overlaps with `wikimedia/wikipedia`.
- **Preset:** no (redundant with Wikipedia)
```python
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
```

### roneneldan/TinyStories
- **Config / split:** `default` / `train` (also `validation`)
- **Columns:** `text`
- **License:** CDLA-Sharing-1.0 (data sharing license, not fully permissive)
- **Size:** 2,119,719 train + 21,990 validation
- **Language variant:** English (synthetic children's stories)
- **Good for:** tiny-model warmup or curriculum starts; very low linguistic diversity for a 2048-context model.
- **Preset:** no (share-alike data license and limited value at this scale)
```python
ds = load_dataset("roneneldan/TinyStories", split="train")
```

### monology/pile-uncopyrighted
- **Config / split:** `default` / `train`
- **Columns:** `text`, `meta`
- **License:** Other (each Pile component has its own upstream license)
- **Size:** 100M–1B rows (Hub size tag)
- **Language variant:** English-dominant, mixed
- **Good for:** diverse English text (books, code, papers, web). The "uncopyrighted" name does not mean a single clear license; check component terms.
- **Preset:** no (license "other")
```python
ds = load_dataset("monology/pile-uncopyrighted", split="train")
```

### manu/project_gutenberg
- **Config / split:** `default` / `en`
- **Columns:** `id`, `text`
- **License:** None / unclear on the Hub (the underlying texts are public domain in the US; Project Gutenberg's terms apply)
- **Size:** 10K–100K rows (Hub size tag)
- **Language variant:** English config of a multilingual set
- **Good for:** public-domain books. Prefer `pg19` (Apache-2.0) when a clean license tag matters.
- **Preset:** no (no license tag)
```python
ds = load_dataset("manu/project_gutenberg", split="en")
```

## 4. Slang / colloquial / internet language

Read this section with the caveats: almost all slang corpora are user-generated, unmoderated, and often scraped. Expect profanity, slurs, sexual content, personal information, joke definitions and duplicated entries. Filter aggressively before training and do not ship them without a license review.

### georgiyozhegov/urbandictionary
- **Config / split:** `default` / `train`
- **Columns:** `id`, `time`, `score`, `word`, `definition`, `example`
- **License:** CC-BY-SA-4.0 (uploader's tag; Urban Dictionary's own terms may impose more)
- **Size:** 152,941 rows
- **Language variant:** English, informal internet register
- **Good for:** a large Urban Dictionary scrape; definitions and examples of contemporary slang. Quality varies wildly.
- **Preset:** yes (`lm`, `text_key: definition`)
```python
ds = load_dataset("georgiyozhegov/urbandictionary", split="train")
```

### LM-Lexicon/Slang
- **Config / split:** `default` / `train` (also `validation`, `test`)
- **Columns:** `term`, `pos`, `context`, `definition`, `source`, `synonyms`, `instruction`
- **License:** MIT
- **Size:** 411,382 train + 57,883 validation + 38,371 test (507,636 total)
- **Language variant:** English
- **Good for:** a large slang lexicon with usage context and an `instruction` field. The MIT license covers the compilation, not necessarily every upstream definition; the sample contains Urban-Dictionary-style noise, so filter by definition length and quality.
- **Preset:** yes (`lm`, `text_key: definition`)
```python
ds = load_dataset("LM-Lexicon/Slang", split="train")
```

### daspartho/urban_dictionary
- **Config / split:** `default` / `train`
- **Columns:** `word`, `definition`, `example`
- **License:** None (no license tag)
- **Size:** 73,405 rows
- **Language variant:** English, informal internet register
- **Good for:** a smaller Urban Dictionary scrape. No license, so documentation/eval only.
- **Preset:** no (no license)
```python
ds = load_dataset("daspartho/urban_dictionary", split="train")
```

### MLBtrio/genz-slang-dataset
- **Config / split:** `default` / `train`
- **Columns:** `Slang`, `Description`, `Example`, `Context`
- **License:** None (no license tag)
- **Size:** 1,779 rows
- **Language variant:** English (Gen-Z slang)
- **Good for:** compact slang glossary with examples. Tiny; useful for eval or prompt seeds, not bulk training.
- **Preset:** no (no license)
```python
ds = load_dataset("MLBtrio/genz-slang-dataset", split="train")
```

### jesscusi/english-slang
- **Config / split:** `default` / `train`
- **Columns:** `Text`, `Label`
- **License:** None (no license tag)
- **Size:** <1K rows
- **Language variant:** English
- **Good for:** a tiny slang/non-slang classifier. Too small for LM training.
- **Preset:** no (no license, tiny)
```python
ds = load_dataset("jesscusi/english-slang", split="train")
```

### tasksource/idioms-nli
- **Config / split:** `default` / `train` (also `test`)
- **Columns:** `premise`, `hypothesis`, `label`
- **License:** None (no license tag)
- **Size:** 20,369 train + 3,350 test
- **Language variant:** English
- **Good for:** idiom understanding as an NLI task (does the paraphrase preserve the idiomatic meaning?). No license.
- **Preset:** no (no license; NLI schema)
```python
ds = load_dataset("tasksource/idioms-nli", split="train")
```

### manupinasco/idioms_urban_dic
- **Config / split:** `default` / `train`
- **Columns:** `Position`, `Term`, `Definition`, `Example`, `Author and Date`, `Author`, and many link/share columns
- **License:** None (no license tag)
- **Size:** <1K rows
- **Language variant:** English (Urban Dictionary idioms)
- **Good for:** a tiny idiom glossary. No license; not worth the risk.
- **Preset:** no (no license, tiny)
```python
ds = load_dataset("manupinasco/idioms_urban_dic", split="train")
```

### anupamaditya/genz-slang-instruction-dataset
- **Config / split:** `default` / `train`
- **Columns:** `Slang`, `Description`, `Example`, `Context`, `instruction`
- **License:** Apache-2.0
- **Size:** 1K–10K rows (Hub size tag)
- **Language variant:** English (Gen-Z slang)
- **Good for:** an instruction prompt template for slang interpretation. There is no `output` column, so it does not fit the `instruction` preset format.
- **Preset:** no (schema mismatch)
```python
ds = load_dataset("anupamaditya/genz-slang-instruction-dataset", split="train")
```

### Programmer-RD-AI/genz-slang-pairs-1k
- **Config / split:** `default` / `train`
- **Columns:** `normal`, `gen_z`
- **License:** CC-BY-4.0
- **Size:** 1K–10K rows (Hub size tag)
- **Language variant:** English (Gen-Z slang)
- **Good for:** style-transfer pairs (plain English to slang). No standard preset format.
- **Preset:** no (schema mismatch)
```python
ds = load_dataset("Programmer-RD-AI/genz-slang-pairs-1k", split="train")
```

### Gooogr/pie_idioms
- **Config / split:** `default` / `train` (also `validation`, `test`)
- **Columns:** `idiom`, `is_pie`, `tokens`, `ner_tags`
- **License:** CC-BY-4.0
- **Size:** 10K–100K rows (Hub size tag)
- **Language variant:** English
- **Good for:** idiom identification and token-level NER inside sentences. Not a text-generation preset.
- **Preset:** no (schema mismatch)
```python
ds = load_dataset("Gooogr/pie_idioms", split="train")
```

### cardiffnlp/tweet_eval
- **Config / split:** `irony` / `train` (also `validation`, `test`; many other configs: `emoji`, `emotion`, `hate`, `offensive`, `sentiment`, stance tasks)
- **Columns:** `text`, `label`
- **License:** Unknown ("unknown" tag)
- **Size:** 200,785 rows total; `irony` has 2,862 train + 955 validation + 784 test
- **Language variant:** English tweets (internet register)
- **Good for:** irony/sentiment/offense classification. Tweets are subject to X/Twitter terms and the license is unknown, so classification/eval only.
- **Preset:** no (license unknown; classification schema)
```python
ds = load_dataset("cardiffnlp/tweet_eval", "irony", split="train")
```

### SocialGrep/one-million-reddit-jokes
- **Config / split:** `default` / `train`
- **Columns:** `type`, `id`, `subreddit.id`, `subreddit.name`, `subreddit.nsfw`, `created_utc`, `permalink`, `domain`, `url`, `selftext`, `title`, `score`
- **License:** CC-BY-4.0
- **Size:** 1,000,000 rows
- **Language variant:** English, Reddit register
- **Good for:** informal, joke-heavy Reddit text. `selftext` is empty for link posts; prefer `title` or filter to non-empty `selftext`. User-generated and often NSFW.
- **Preset:** no (documented as a colloquial source; `webis/tldr-17` already covers Reddit in the LM presets)
```python
ds = load_dataset("SocialGrep/one-million-reddit-jokes", split="train")
```

## Notes

- **Verification date:** 2026-12-14. Re-run the API checks if a repo is updated; dataset revisions move.
- **Presets:** 15 added (6 `chat`, 9 `lm`) in `data/v4_sources_en.json`. `databricks/databricks-dolly-15k` was validated but not duplicated because it is already in `data/v4_sources.json`.
- **Non-commercial licenses:** `tatsu-lab/alpaca` and `vicgalle/alpaca-gpt4` (CC-BY-NC-4.0), `allenai/sciq` (CC-BY-NC-3.0). None of them are presets.
- **Unclear / other licenses:** `HuggingFaceTB/smoltalk` (mixed), `teknium/OpenHermes-2.5` (none), `stanfordnlp/coqa` (other), `microsoft/ms_marco` (none), `monology/pile-uncopyrighted` (other), `manu/project_gutenberg` (none), `cardiffnlp/tweet_eval` (unknown), and every slang set with "None" in the table.
- **Viewer unavailable (HTTP 501):** `Open-Orca/OpenOrca`, `deepmind/pg19`, `allenai/quoref`, `webis/tldr-17`. Their config/split/columns were confirmed from `splits` plus the dataset card (`dataset_info` or "Data Fields") instead of `first-rows`.
- **Upstream terms still apply** even when the Hub tag looks permissive: Wikipedia (CC-BY-SA/GFDL), Reddit content (Reddit terms), Urban Dictionary (site terms), tweets (X terms), Common Crawl pages (original site rights). The CC0/ODC-BY/CC-BY tags describe the compilation, not necessarily every document.
- **User-generated content:** the slang and Reddit sources need NSFW/profanity filters, PII scrubbing, deduplication and length filters before training. Urban Dictionary definitions in particular are often jokes, offensive, or about the word rather than usable prose.
- **Sequence length 2048:** most chat rows are short; pack them (or use the repo's packing logic) rather than padding. `pg19` and book-like sources are the best fit for genuinely long sequences.
- **Language overlap:** `allenai/tulu-3-sft-mixture` and `OpenAssistant/oasst1` contain Thai as well as English. Coordinate with `docs/THAI_DATASETS.md` before adding them anywhere, or the same data will be counted twice.
- **Not included:** `Helsinki-NLP/open_subtitles` and `daily_dialog` were considered for colloquial dialogue, but the datasets-server could not confirm their configs/splits (HTTP 501/404) and their licenses are unknown or non-commercial, so they were left out rather than guessed. `allenai/drop` returned 401 and was dropped.
- **Licenses must be re-checked before release.** Hub license tags are set by uploaders and can be wrong or stale; this catalog records what the Hub says, not a legal clearance.
