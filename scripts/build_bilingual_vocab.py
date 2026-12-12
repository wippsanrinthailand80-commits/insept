#!/usr/bin/env python3
"""Merge + clean bilingual TH/EN vocabularies collected by the subagents.

Deduplicates, removes junk/errors, normalizes, and writes clean merged lists.
Input/output paths are CLI-configurable; defaults match the subagent tasks.
No LLM. Deterministic + auditable.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

THAI_RE = re.compile(r"^[\u0E00-\u0E7F\u1A20-\u1A7F]+$")
EN_RE = re.compile(r"^[a-z]+$")
DUP_LINE = re.compile(r"\s*\|\s*")
WS = re.compile(r"\s+")


def clean_thai_token(w: str) -> str:
    s = unicodedata.normalize("NFC", w.strip())
    s = re.sub(r"^\([^)]*\)\s*", "", s)
    s = re.sub(r"\s*\([^)]*\)$", "", s)
    s = re.sub(r"^[.\-]+|[.\-]+$", "", s)
    s = WS.sub("", s)
    return s


def clean_en_token(w: str) -> str:
    return WS.sub("", unicodedata.normalize("NFC", w).lower())


def merge_file(path: Path, *, is_thai: bool) -> tuple[list[str], int]:
    """Return (kept_words, rejected_count). Dedupes by normalized form."""
    if not path.exists():
        print(f"  skip (missing): {path}")
        return [], 0
    kept: list[str] = []
    seen: set[str] = set()
    rejected = 0
    regex = THAI_RE if is_thai else EN_RE
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        for part in DUP_LINE.split(raw):  # tolerate "a | b | c" lines
            w = clean_thai_token(part) if is_thai else clean_en_token(part)
            if not regex.fullmatch(w):
                rejected += 1
                continue
            if w in seen:
                continue
            seen.add(w)
            kept.append(w)
    return kept, rejected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thai", nargs="*", default=[Path("/sdcard/thai_dialect_raw.txt"), Path("data/thai_vocab_all.txt")])
    ap.add_argument("--english", nargs="*", default=[Path("/sdcard/english_words_all.txt"), Path("/sdcard/english_words_raw.txt"), Path("data/english_vocab_30000.txt")])
    ap.add_argument("--out-thai", type=Path, default=Path("data/thai_vocab_rp.txt"))
    ap.add_argument("--out-english", type=Path, default=Path("data/english_vocab_rp.txt"))
    ap.add_argument("--report", type=Path, default=Path("data/bilingual_vocab_report.json"))
    args = ap.parse_args()

    print("[Thai]"); thai: list[str] = []; seen: set[str] = set(); thai_rejected = 0
    for p in args.thai:
        kept, rej = merge_file(p, is_thai=True); thai_rejected += rej
        for w in kept:
            if w not in seen:
                seen.add(w); thai.append(w)
        print(f"  {p}: +{len(kept)} (rejected {rej})")

    print("[English]"); english: list[str] = []; seen: set[str] = set(); en_rejected = 0
    for p in args.english:
        kept, rej = merge_file(p, is_thai=False); en_rejected += rej
        for w in kept:
            if w not in seen:
                seen.add(w); english.append(w)
        print(f"  {p}: +{len(kept)} (rejected {rej})")

    args.out_thai.parent.mkdir(parents=True, exist_ok=True)
    args.out_thai.write_text("\n".join(thai) + "\n", encoding="utf-8")
    args.out_english.write_text("\n".join(english) + "\n", encoding="utf-8")

    report = {
        "thai": {"unique": len(thai), "rejected": thai_rejected, "sources": [str(p) for p in args.thai], "out": str(args.out_thai)},
        "english": {"unique": len(english), "rejected": en_rejected, "sources": [str(p) for p in args.english], "out": str(args.out_english)},
        "note": "Deterministic dedup + filtering only. No LLM validation, no license/provenance clearance, no claim these are error-free. Review regional dialect entries manually.",
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nThai unique: {len(thai):,} (rejected {thai_rejected:,})")
    print(f"English unique: {len(english):,} (rejected {en_rejected:,})")
    print("report:", args.report)


if __name__ == "__main__":
    main()