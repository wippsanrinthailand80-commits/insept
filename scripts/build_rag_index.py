#!/usr/bin/env python3
"""Build a persistent RAG index from documents.

    python3 scripts/build_rag_index.py \
        --docs data/rag_demo_corpus \
        --out indexes/insept_v4_rag \
        --config configs/rag_v4.json

Retrieval only: this never loads a generator, so it runs happily on CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from rag.chunking import load_documents
from rag.config import RagConfig
from rag.retriever import HybridRetriever


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, nargs="+", required=True, help="files or directories (.txt/.md/.json/.jsonl)")
    ap.add_argument("--out", type=Path, default=ROOT / "indexes" / "insept_v4_rag")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "rag_v4.json")
    ap.add_argument("--embedding-backend", choices=["auto", "sentence-transformers", "hash"], default=None)
    ap.add_argument("--embedding-model", default=None)
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--chunk-overlap", type=int, default=None)
    args = ap.parse_args()

    cfg = RagConfig.load(args.config if args.config.exists() else None)
    if args.embedding_backend:
        cfg.embedding_backend = args.embedding_backend
    if args.embedding_model:
        cfg.embedding_model = args.embedding_model
    if args.chunk_size:
        cfg.chunk_size = args.chunk_size
    if args.chunk_overlap is not None:
        cfg.chunk_overlap = args.chunk_overlap
    cfg.validate()

    documents = []
    for path in args.docs:
        documents.extend(load_documents(path))
    print(f"loaded {len(documents)} documents from {len(args.docs)} path(s)")

    retriever = HybridRetriever.from_documents(documents, cfg)
    out = retriever.save(args.out)
    meta = {
        "documents": len(documents),
        "chunks": len(retriever),
        "embedder": retriever.embedder.name,
        "dim": retriever.embedder.dim,
        "docs_paths": [str(p) for p in args.docs],
        "config": cfg.to_dict(),
    }
    (out / "build_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"indexed {len(retriever)} chunks -> {out}")
    print(f"embedder: {retriever.embedder.name} (dim={retriever.embedder.dim})")


if __name__ == "__main__":
    main()
