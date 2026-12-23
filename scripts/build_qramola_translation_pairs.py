#!/usr/bin/env python3
"""Build QRaMola <-> plain-text translation pairs the model can train on.

Reads user/assistant turns from a chat JSONL (default ``data/train_full.jsonl``),
turns each distinct short text into a lossless QRaMola V2 wire line, and writes
both directions as chat-format rows::

    {"messages": [system, user, assistant], "direction": ..., "lang": ..., ...}

so the output can be fed straight to ``scripts/train_v4.py --data ...`` or
``scripts/train_qa_from_scratch.py --data ...`` (extra keys are ignored by
both loaders, and assistant-only masking applies to the translation target).

    python3 scripts/build_qramola_translation_pairs.py               # defaults
    python3 scripts/build_qramola_translation_pairs.py --limit 200 \
        --out data/qramola_translation_pairs.jsonl

This is what teaches the model to *translate* QRaMola. The existing
``data/qramola_corpus.txt`` (V1 random codes) only teaches its surface shape.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from qramola_translate import DIRECTIONS, make_translation_pair  # noqa: E402


def collect_texts(path: Path, *, limit: int, max_chars: int) -> list[str]:
    seen: set[str] = set()
    texts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for msg in row.get("messages", []):
            if msg.get("role") not in ("user", "assistant"):
                continue  # translating system prompts teaches the model nothing useful
            content = (msg.get("content") or "").strip()
            if not content or len(content) > max_chars or content in seen:
                continue
            seen.add(content)
            texts.append(content)
            if len(texts) >= limit:
                return texts
    return texts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "train_full.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "qramola_translation_pairs.jsonl")
    ap.add_argument("--limit", type=int, default=1000, help="distinct source texts (x2 directions)")
    ap.add_argument("--max-chars", type=int, default=400, help="skip longer turns so pairs fit training seq")
    args = ap.parse_args()
    if not args.data.exists():
        raise SystemExit(f"missing data file: {args.data}")

    texts = collect_texts(args.data, limit=args.limit, max_chars=args.max_chars)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("w", encoding="utf-8") as f:
        for text in texts:
            for direction in DIRECTIONS:
                pair = make_translation_pair(text, direction)  # asserts lossless
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                written += 1
    print(json.dumps({"source_texts": len(texts), "pairs_written": written, "out": str(args.out)}))
    if texts:
        example_wire = make_translation_pair(texts[0], "to_qramola")["target"]
        print(f"example: {texts[0][:40]!r} -> {example_wire[:80]}...")


if __name__ == "__main__":
    main()
