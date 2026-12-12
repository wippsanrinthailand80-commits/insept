#!/usr/bin/env python3
"""Merge the Thai and English word lists into one open dictionary (JSONL)."""
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thai", type=Path, default=Path("data/thai_vocab_all.txt"))
    ap.add_argument("--english", type=Path, default=Path("data/english_vocab_30000.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/combined_dictionary.jsonl"))
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out.open("w", encoding="utf-8") as f:
        for path, lang in ((args.thai, "th"), (args.english, "en")):
            for line in path.read_text(encoding="utf-8").splitlines():
                w = line.strip()
                if not w:
                    continue
                f.write(json.dumps(
                    {"word": w, "lang": lang, "source": "vocab", "tags": []},
                    ensure_ascii=False,
                ) + "\n")
                count += 1
    print(f"Wrote {count:,} dictionary entries to {args.out}")


if __name__ == "__main__":
    main()
