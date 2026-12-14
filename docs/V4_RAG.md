# insept V4 — RAG / chatbot pipeline (text-to-text)

Retrieval happens **before** generation. Documents are retrieved, rendered as
untrusted context, and only then does a text-to-text generator see the question.
Every claim taken from context is expected to carry a `[source:ID]` tag, and the
pipeline verifies that cited IDs exist in the retrieved set.

```text
question
   │
   ├─ BM25 (Thai chars + English words) ─┐
   └─ dense embeddings (multilingual) ───┤
                                         ▼
                              RRF fusion + heuristic rerank
                                         ▼
                                  top-k chunks
                                         ▼
                        prompt: system + untrusted context
                                         ▼
             generator: echo | insept V4 checkpoint | HF model
                                         ▼
                    answer + citation-ID integrity check
```

## Task type: text-to-text (not free-form text generation)

This pipeline is a **text-to-text** system: it takes a question plus retrieved
context and returns a grounded answer with citations. That is a different job
from the rest of the repo, which builds **text generators** (next-token
continuation: `src/insept_chat.py`, GGUF/llama.cpp, roleplay formatting).

| | text generator (rest of repo) | text-to-text RAG (this pipeline) |
| --- | --- | --- |
| input | a prompt / chat prefix | a question + retrieved documents |
| output | free-form continuation | answer restricted to context, with `[source:ID]` |
| failure mode | gibberish, drift, hallucinated facts | abstain, wrong retrieval, unsupported citation |
| quality signal | fluency / LM loss | recall@k, citation validity, abstention |

The generator backend inside the pipeline (`echo`, `insept`, `transformers`)
is a component, not the system: retrieval runs first, and the generator never
sees the raw index. A stronger generator improves wording; it does not fix
retrieval, and retrieval does not create knowledge the model lacks.

## Modules

| Path | Role |
| --- | --- |
| `src/rag/chunking.py` | load `.txt/.md/.json/.jsonl`, overlapping chunks, stable ids |
| `src/rag/embeddings.py` | sentence-transformers backend + deterministic `hash` fallback |
| `src/rag/vector_store.py` | numpy exact cosine search, optional FAISS, save/load |
| `src/rag/bm25.py` | precomputed Okapi BM25 over the project tokenizer |
| `src/rag/fusion.py` | Reciprocal Rank Fusion, weighted fusion, heuristic/cross-encoder rerank |
| `src/rag/retriever.py` | hybrid retriever (dense + lexical + rerank) |
| `src/rag/prompt.py` | context block + system prompt (data ≠ instructions) |
| `src/rag/generator.py` | `echo` (extractive), `insept` (ScratchGPT), `transformers` (HF) |
| `src/rag/pipeline.py` | `RagPipeline.answer()` + citation checks + save/load |
| `src/rag/evaluate.py` | recall@k, hit@k, MRR, nDCG, EM, token F1, citation/abstention rates |

## Quickstart (CPU, no model download)

```bash
python3 scripts/build_rag_index.py --docs data/rag_demo_corpus \
  --out indexes/insept_v4_rag --embedding-backend hash

python3 scripts/rag_chat.py --index indexes/insept_v4_rag \
  --ask "insept V4 ใช้ context length เท่าไร"

python3 scripts/rag_evaluate.py --index indexes/insept_v4_rag \
  --eval data/rag_eval/demo_eval.jsonl --report reports/demo.json
```

## With real embeddings + a real generator (Colab T4)

```bash
pip install -U sentence-transformers faiss-cpu

python3 scripts/build_rag_index.py --docs data/rag_demo_corpus \
  --out indexes/insept_v4_rag            # embedding_backend=auto

python3 scripts/rag_chat.py --index indexes/insept_v4_rag \
  --generator transformers --model Qwen/Qwen2.5-1.5B-Instruct \
  --ask "How does the pipeline combine dense and BM25 retrieval?"
```

Use the project's own checkpoint instead:

```bash
python3 scripts/rag_chat.py --index indexes/insept_v4_rag \
  --generator insept \
  --checkpoint checkpoints/insept_v4/best.pt \
  --tokenizer tokenizer/tokenizer.json \
  --ask "V4 context length?"
```

The `insept` backend runs the same KV-cache chat wrapper as the rest of the
project (`src/insept_chat.py`), so QRaMola prefix reuse
(`src/qramola_kv.py`) still applies to the prefix portion of the prompt.

## Building a labeled eval set

`scripts/build_rag_eval.py` parses `data/thai_qa_full.jsonl`
(`จากบทความ:\n<passage>\n\nคำถาม: <question>`), dedupes passages into
documents and emits exact chunk ids as `relevant_ids` using the same chunker
and config as the index:

```bash
python3 scripts/build_rag_eval.py --limit 300
python3 scripts/build_rag_index.py --docs data/rag_eval/thai_qa_corpus.jsonl \
  --out indexes/thai_qa_rag
python3 scripts/rag_evaluate.py --index indexes/thai_qa_rag \
  --eval data/rag_eval/thai_qa_eval.jsonl --no-answers --k 6
```

The derived corpus/eval files are gitignored; source data licensing is tracked
in `data/DATASET_SOURCES.md` (XQuAD TH is CC BY-SA 4.0).

## Design decisions

- **Retrieval before generation is enforced**, not optional: `RagPipeline`
  builds the context block first; generators receive messages, not the raw
  index. There is no tool-calling loop.
- **Two retrievers on purpose.** Thai has no spaces, so BM25 runs over
  per-character Thai tokens + English words; dense embeddings cover semantics
  and synonyms. RRF needs no score calibration.
- **`echo` is not a fake LLM.** It quotes one retrieved sentence and its
  citation; it exists so the plumbing can be tested and demoed offline.
- **Citations are checked, not trusted.** `check_citations` reports unknown
  ids. ID validity does not prove the source supports the claim.
- **Dependency fallbacks.** numpy is the only hard dependency; FAISS,
  sentence-transformers, torch and transformers are optional and degrade
  gracefully (`hash` embedder, numpy search, `echo` generator).

## Known limits

- The V4 scratch checkpoints are undertrained; fluent factual answers are not
  guaranteed even with perfect retrieval. Pair the retriever with an HF model
  for usable generation today.
- `heuristic` reranking is lexical; the cross-encoder path is optional and
  needs sentence-transformers.
- Evaluation is automatic and shallow. Human review of citations, abstention
  and safety is still required before claiming quality.
- The demo corpus is tiny; retrieval numbers on it are illustrative, not
  benchmarks.

## Tests

```bash
python3 -m pytest tests -q -k "rag or v4 or qramola"
```

`tests/test_rag_*.py` run with numpy only. Training-side tests skip when torch
is absent.
