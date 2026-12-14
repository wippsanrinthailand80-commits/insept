#!/usr/bin/env python3
"""Build a retrieval eval set from the project's real Thai Q&A data.

Source rows look like:
    user: "จากบทความ:\\n<passage>\\n\\nคำถาม: <question>"

Outputs (defaults):
    data/rag_eval/thai_qa_corpus.jsonl  one document per unique passage
    data/rag_eval/thai_qa_eval.jsonl    question + gold answer + relevant chunk ids

Relevant ids are computed with the same chunker/config as the index, so they
stay exact even when a passage spans several chunks.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from rag.chunking import chunk_documents
from rag.config import RagConfig
from retrieval import Document

Q_SPLIT = re.compile(r"\n\s*คำถาม:\s*")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=ROOT / "data" / "thai_qa_full.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "rag_eval")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "rag_v4.json")
    ap.add_argument("--limit", type=int, default=300, help="max eval questions")
    args = ap.parse_args()

    cfg = RagConfig.load(args.config if args.config.exists() else None)
    rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]

    docs: dict[str, Document] = {}
    eval_rows = []
    for i, row in enumerate(rows, 1):
        messages = row.get("messages") or []
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        answer = next((m["content"] for m in messages if m.get("role") == "assistant"), "")
        if "จากบทความ:" not in user:
            continue
        body = user.split("จากบทความ:", 1)[1].lstrip("\n\ufeff")
        parts = Q_SPLIT.split(body, maxsplit=1)
        if len(parts) != 2:
            continue
        passage, question = parts[0].strip(), parts[1].strip()
        if len(passage) < 80 or not question or not answer:
            continue
        doc_id = f"thaiqa-{i:05d}"
        title = question[:80]
        docs[doc_id] = Document(id=doc_id, text=passage, metadata={"title": title, "source": "thai_qa_full"})
        eval_rows.append({"id": doc_id, "question": question, "answers": [answer], "doc_id": doc_id})
        if len(eval_rows) >= args.limit:
            break

    chunks = chunk_documents(list(docs.values()), chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap, min_chunk_chars=cfg.min_chunk_chars)
    by_doc: dict[str, list[str]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c.id)
    for row in eval_rows:
        row["relevant_ids"] = by_doc.get(row.pop("doc_id"), [])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = args.out_dir / "thai_qa_corpus.jsonl"
    eval_path = args.out_dir / "thai_qa_eval.jsonl"
    with corpus_path.open("w", encoding="utf-8") as f:
        for doc in docs.values():
            f.write(json.dumps({"id": doc.id, "title": doc.metadata.get("title"), "text": doc.text}, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for row in eval_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"documents={len(docs)} chunks={len(chunks)} eval_questions={len(eval_rows)}")
    print("corpus:", corpus_path)
    print("eval:  ", eval_path)


if __name__ == "__main__":
    main()
