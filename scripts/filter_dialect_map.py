#!/usr/bin/env python3
"""Filter Thai regional-dialect map JSON into clean Thai word tokens.

Splits slash-comma variants, NFC-normalizes, keeps only pure Thai script
tokens (no spaces/punct/latin), dedupes, and appends to a Thai vocab file.
Deterministic; no LLM validation. Regional dialect words are NOT error-free.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

THAI_RE = re.compile(r"^[\u0E00-\u0E7F]+$")
SPLIT_RE = re.compile(r"[/;/]|\s*\|\s*")
WS = re.compile(r"\s+")


def clean(w: str) -> str:
    s = unicodedata.normalize("NFC", (w or "").strip())
    s = re.sub(r"\([^)]*\)$", "", s).strip()
    s = WS.sub("", s)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=Path, default=Path("/sdcard/thai_dialect_map.json"))
    ap.add_argument("--vocab", type=Path, default=Path("data/thai_vocab_rp.txt"))
    ap.add_argument("--report", type=Path, default=Path("data/dialect_map_report.json"))
    args = ap.parse_args()

    d = json.loads(args.map.read_text(encoding="utf-8"))
    existing = set(args.vocab.read_text(encoding="utf-8").splitlines()) if args.vocab.exists() else set()

    found: list[str] = []
    seen: set[str] = set()
    rejected = 0
    by_region: dict[str, int] = {}

    for region, entries in d.items():
        if not isinstance(entries, list):
            continue
        n = 0
        for entry in entries:
            form = entry.get("form", "") if isinstance(entry, dict) else ""
            for part in SPLIT_RE.split(form):
                w = clean(part)
                if not w:
                    continue
                if not THAI_RE.fullmatch(w):
                    rejected += 1
                    continue
                if w in seen:
                    continue
                seen.add(w)
                found.append(w)
                n += 1
        by_region[region] = n

    appended = [w for w in found if w not in existing]
    existing.update(appended)
    args.vocab.write_text("\n".join(sorted(existing)) + "\n", encoding="utf-8")

    report = {
        "map_source": str(args.map),
        "regions": by_region,
        "dialect_tokens_seen": len(found),
        "new_appended": len(appended),
        "rejected": rejected,
        "thai_vocab_total": len(existing),
        "note": "Slash variants split + NFC + Thai-script filter + dedupe. No LLM validation of meaning/branch/region accuracy; review dialect entries manually.",
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()