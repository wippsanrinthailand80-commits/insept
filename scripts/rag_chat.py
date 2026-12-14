#!/usr/bin/env python3
"""Text-to-text RAG chat over a built index (retrieval happens first).

Examples
--------
    # zero-model demo (extractive, honest): shows retrieval + citations
    python3 scripts/rag_chat.py --index indexes/insept_v4_rag --ask "..."

    # real generation with the same index
    python3 scripts/rag_chat.py --index indexes/insept_v4_rag \
        --generator transformers --model Qwen/Qwen2.5-1.5B-Instruct --ask "..."

    # interactive
    python3 scripts/rag_chat.py --index indexes/insept_v4_rag
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from rag.config import RagConfig
from rag.generator import load_generator
from rag.pipeline import RagPipeline
from rag.retriever import HybridRetriever


def print_answer(result) -> None:
    print("\nANSWER:\n" + result.answer.strip())
    if result.cited_ids:
        print("\nCITED:", ", ".join(result.cited_ids))
    if result.unknown_citations:
        print("INVALID CITATIONS (not in retrieved set):", ", ".join(result.unknown_citations))
    print("\nSOURCES:")
    for r in result.retrieved:
        title = r.metadata.get("title") or r.metadata.get("source") or r.id
        snippet = r.text[:160].replace("\n", " ")
        print(f"  {r.citation} score={r.score:.3f} {title}\n    {snippet}…")
    print(f"\n({result.latency_s:.2f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "rag_v4.json")
    ap.add_argument("--generator", choices=["echo", "insept", "transformers"], default=None)
    ap.add_argument("--model", default=None, help="HF model for --generator transformers")
    ap.add_argument("--checkpoint", default=None, help="scratch .pt for --generator insept")
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json for --generator insept")
    ap.add_argument("--ask", default=None, help="single question; omit for interactive")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    if not args.index.exists():
        raise SystemExit(f"index not found: {args.index}. Run scripts/build_rag_index.py first.")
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
    print(f"[rag] index={args.index} chunks={len(retriever)} generator={cfg.generator}", file=sys.stderr)

    def run(question: str) -> None:
        result = pipeline.answer(
            question,
            k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False))
        else:
            print_answer(result)

    if args.ask:
        run(args.ask)
        return
    print("Interactive RAG chat. Empty line or Ctrl-D to exit.")
    while True:
        try:
            question = input("\nYOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break
        run(question)


if __name__ == "__main__":
    main()
