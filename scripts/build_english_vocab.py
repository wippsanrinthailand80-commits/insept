#!/usr/bin/env python3
"""Build a frequency-ordered 30,000-word English vocabulary.

Sources:
  - Google 20k most common English words (frequency ordered)
  - dwyl/english-words words_alpha.txt (supplement to reach 30k)

The supplement is sampled deterministically across the alphabetical list so
it covers the whole alphabet instead of only 'a...' words.
"""
import argparse
import urllib.request
from pathlib import Path

GOOGLE_20K = "https://raw.githubusercontent.com/first20hours/google-10000-english/master/20k.txt"
WORDS_ALPHA = "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt"


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode("utf-8", errors="ignore")


def valid(word: str) -> bool:
    return word.isalpha() and 1 <= len(word) <= 20


def build(target: int) -> list[str]:
    high = [w.strip().lower() for w in fetch(GOOGLE_20K).splitlines()]
    alpha = [w.strip().lower() for w in fetch(WORDS_ALPHA).splitlines()]

    seen: set[str] = set()
    out: list[str] = []
    for w in high:
        if valid(w) and w not in seen:
            seen.add(w)
            out.append(w)

    # Balanced supplement spread across the alphabetical word list.
    pool = [w for w in alpha if valid(w) and w not in seen]
    pool = list(dict.fromkeys(pool))  # dedupe, keep order
    needed = target - len(out)
    if needed > 0:
        if len(pool) < needed:
            raise RuntimeError(f"Only {len(pool)} supplement words, need {needed}")
        step = len(pool) / needed
        picked = [pool[min(int(i * step), len(pool) - 1)] for i in range(needed)]
        for w in picked:
            if w not in seen:
                seen.add(w)
                out.append(w)

    # Final safety: top up sequentially if duplicates shortened the list.
    if len(out) < target:
        for w in pool:
            if len(out) >= target:
                break
            if w not in seen:
                seen.add(w)
                out.append(w)
    return out[:target]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=30000)
    ap.add_argument("--out", type=Path, default=Path("data/english_vocab_30000.txt"))
    args = ap.parse_args()

    words = build(args.target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"Wrote {len(words)} English words to {args.out}")
    print("First 20:", ", ".join(words[:20]))


if __name__ == "__main__":
    main()
