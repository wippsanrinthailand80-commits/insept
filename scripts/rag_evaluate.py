#!/usr/bin/env python3
"""Evaluate a RAG pipeline: retrieval (recall@k, MRR, nDCG) + answer proxies.

    python3 scripts/rag_evaluate.py \
        --index indexes/insept_v4_rag \
        --eval data/rag_eval/thai_qa_eval.jsonl \
        --report reports/rag_eval.json

Eval row schema (JSONL):
    {"id": "q1", "question": "...", "answers": ["..."], "relevant_ids": ["doc#0"]}

`relevant_ids` are chunk ids from build_rag_index output. If omitted, retrieval
metrics are 0 and only answer proxies are reported — do not read that as quality.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from rag.config import RagConfig
from rag.evaluate import evaluate_pipeline, load_eval_rows
from rag.generator import load_generator
from rag.pipeline import RagPipeline
from rag.retriever import HybridRetriever


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "rag_v4.json")
    ap.add_argument("--report", type=Path, default=ROOT / "reports" / "rag_eval.json")
    ap.add_argument("--generator", choices=["echo", "insept", "transformers"], default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-answers", action="store_true", help="retrieval metrics only")
    args = ap.parse_args()

    cfg = RagConfig.load(args.config if args.config.exists() else None)
    if args.generator:
        cfg.generator = args.generator
    if args.model:
        cfg.generator_model = args.model
    if args.checkpoint:
        cfg.generator_checkpoint = args.checkpoint
    if args.tokenizer:
        cfg.generator_tokenizer = args.tokenizer
    cfg.validate()

    retriever = HybridRetriever.load(args.index, cfg)
    pipeline = RagPipeline(retriever, load_generator(cfg), cfg)
    rows = load_eval_rows(args.eval)
    report = evaluate_pipeline(pipeline, rows, k=args.k, answer=not args.no_answers, limit=args.limit)

    print(json.dumps({"retrieval": report.retrieval.__dict__, "answer": report.answer.__dict__}, ensure_ascii=False, indent=2))
    for ex in report.per_example:
        print(
            f"{str(ex.get('id')):14} recall@k={ex['recall_at_k']:.3f} mrr={ex['mrr']:.3f} "
            f"f1={ex.get('token_f1', 0):.3f} invalid_cites={len(ex.get('invalid_citations') or [])}"
        )
    out = report.save(args.report)
    print("saved", out)


if __name__ == "__main__":
    main()
