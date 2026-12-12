#!/usr/bin/env python3
"""Bilingual TH/EN dictionary search with four cooperating agents.

Agents (as requested, ~4):
  1. ThaiLookupAgent     -- searches the 60,812-word Thai dictionary
  2. EnglishLookupAgent  -- searches the 30,000-word English dictionary
  3. SlangEnricherAgent  -- adds slang forms + a small OPT-IN mature vocabulary
  4. FilterRankAgent     -- dedupes, filters by level, ranks by match quality

Level policy:
  safe   -> dictionary words only
  slang  -> dictionary + slang (default)
  mature -> everything, including mild romantic/adult-flavoured vocabulary

The "mature" set is deliberately mild (flirt/kiss/hug/naughty, Thai equivalents).
It contains NO explicit sexual material and is off by default.
"""
from __future__ import annotations

import argparse
import difflib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVELS = {"safe": 0, "slang": 1, "mature": 2}

MATCH_SCORE = {"exact": 100, "prefix": 70, "slang": 85, "substring": 40, "fuzzy": 20}


@dataclass
class Entry:
    word: str
    lang: str
    source: str = "vocab"
    note: str = ""
    level: str = "safe"
    match: str = "exact"
    score: int = 0

    def to_dict(self) -> dict:
        return {
            "word": self.word, "lang": self.lang, "source": self.source,
            "note": self.note, "level": self.level, "match": self.match,
        }


class DictionaryStore:
    def __init__(self) -> None:
        self.entries: list[Entry] = []
        self.by_lang: dict[str, list[Entry]] = {"th": [], "en": []}
        p = ROOT / "data" / "combined_dictionary.jsonl"
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    e = Entry(word=d["word"], lang=d["lang"], source="vocab")
                    self.entries.append(e)
                    self.by_lang[d["lang"]].append(e)
        self.slang: dict[str, dict[str, list[dict]]] = {
            "th": json.loads((ROOT / "data" / "slang_th.json").read_text(encoding="utf-8")),
            "en": json.loads((ROOT / "data" / "slang_en.json").read_text(encoding="utf-8")),
        }
        self.slang_levels: dict[tuple[str, str], str] = self._build_slang_levels(self.slang)
        self.safe_base_words: set[tuple[str, str]] = self._build_safe_base_words()

    @staticmethod
    def _build_safe_base_words() -> set[tuple[str, str]]:
        """Words that exist independently in the original (non-slang) dictionary."""
        base: set[tuple[str, str]] = set()
        for lang, rel in (("th", "thai_vocab_all.txt"), ("en", "english_vocab_30000.txt")):
            p = ROOT / "data" / rel
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                w = line.strip()
                if w:
                    base.add((lang, w.lower()))
        return base

    @staticmethod
    def _build_slang_levels(slang: dict) -> dict[tuple[str, str], str]:
        """word.lower() -> required level (safe/slang/mature), incl. canonical + forms."""
        table: dict[tuple[str, str], str] = {}

        def bump(lang: str, word: str, level: str) -> None:
            key = (lang, (word or "").lower())
            if not key[1]:
                return
            if level not in LEVELS:
                level = "slang"
            cur = table.get(key, "safe")
            if LEVELS[level] > LEVELS.get(cur, 0):
                table[key] = level
            else:
                table[key] = cur if cur in LEVELS else "safe"

        for lang, words in slang.items():
            for canonical, forms in words.items():
                form_levels = [f.get("level", "slang") for f in forms] or ["slang"]
                canon_level = max(form_levels, key=lambda l: LEVELS.get(l, 1))
                bump(lang, canonical, canon_level)
                for f in forms:
                    bump(lang, f.get("form", ""), f.get("level", "slang"))
        return table

    def search_lang(self, query: str, lang: str, limit: int) -> list[Entry]:
        q = query.lower()
        out: list[Entry] = []
        for e in self.by_lang[lang]:
            w = e.word.lower()
            if w == q:
                m = "exact"
            elif w.startswith(q):
                m = "prefix"
            elif q in w:
                m = "substring"
            elif lang == "en" and len(q) >= 4 and difflib.SequenceMatcher(None, q, w).ratio() >= 0.82:
                m = "fuzzy"
            else:
                continue
            out.append(Entry(e.word, lang, "vocab", match=m, score=MATCH_SCORE[m]))
            if len(out) >= limit * 3:
                break
        return out


class SearchAgent:
    name = "agent"
    def run(self, query: str, store: DictionaryStore, ctx: dict) -> list[Entry]:  # pragma: no cover
        raise NotImplementedError


class ThaiLookupAgent(SearchAgent):
    name = "thai-lookup"
    def run(self, query: str, store: DictionaryStore, ctx: dict) -> list[Entry]:
        return store.search_lang(query, "th", ctx["limit"])


class EnglishLookupAgent(SearchAgent):
    name = "english-lookup"
    def run(self, query: str, store: DictionaryStore, ctx: dict) -> list[Entry]:
        return store.search_lang(query, "en", ctx["limit"])


class SlangEnricherAgent(SearchAgent):
    name = "slang-enricher"
    def run(self, query: str, store: DictionaryStore, ctx: dict) -> list[Entry]:
        q = query.lower()
        out: list[Entry] = []
        for lang, table in store.slang.items():
            for canonical, forms in table.items():
                for item in forms:
                    form, level = item["form"], item["level"]
                    if q in (canonical.lower(), form.lower()) or q in form.lower() or form.lower() in q:
                        out.append(Entry(form, lang, "slang", item["note"], level,
                                         "slang", MATCH_SCORE["slang"]))
        return out


class FilterRankAgent(SearchAgent):
    name = "filter-rank"
    def run(self, query: str, store: DictionaryStore, ctx: dict) -> list[Entry]:
        ceiling = LEVELS[ctx["level"]]
        groups: dict[tuple[str, str], list[Entry]] = {}
        for e in ctx["candidates"]:
            key_l = (e.lang, e.word.lower())
            # Block a *safe* match only if the word exists solely because slang
            # injected it; an independently-attested dictionary word stays safe.
            slang_gate = (
                LEVELS.get(store.slang_levels.get(key_l, "safe"), 0)
                if key_l not in store.safe_base_words
                else 0
            )
            required = max(LEVELS.get(e.level, 0), slang_gate)
            if required > ceiling:
                continue
            groups.setdefault((e.lang, e.word), []).append(e)

        out: list[Entry] = []
        for (lang, word), items in groups.items():
            key_l = (lang, word.lower())
            # Prefer slang source (has a usage note); otherwise best score.
            best = max(items, key=lambda i: (i.source == "slang") * 50 + i.score)
            word_level = store.slang_levels.get(key_l, best.level)
            out.append(replace(
                best,
                score=best.score + (5 if best.source == "slang" else 0),
                level=word_level if word_level in LEVELS else best.level,
            ))
        out.sort(key=lambda e: (-e.score, e.word))
        return out[: ctx["limit"]]


class DictionaryService:
    """Runs the lookup + slang agents concurrently, then filters and ranks."""

    def __init__(self) -> None:
        self.store = DictionaryStore()
        self.agents: list[SearchAgent] = [
            ThaiLookupAgent(), EnglishLookupAgent(), SlangEnricherAgent(), FilterRankAgent()
        ]

    def search(self, query: str, *, lang: str | None = None, level: str = "slang",
               limit: int = 10) -> list[dict]:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {list(LEVELS)}")
        ctx = {"level": level, "limit": limit, "candidates": []}
        workers = [a for a in self.agents if a.name != "filter-rank"]
        if lang:
            workers = [a for a in workers if a.name in ("thai-lookup" if lang == "th" else "english-lookup", "slang-enricher")]
        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            for result in pool.map(lambda a: a.run(query, self.store, dict(ctx)), workers):
                ctx["candidates"].extend(result)
        filter_agent = next(a for a in self.agents if a.name == "filter-rank")
        return [e.to_dict() for e in filter_agent.run(query, self.store, ctx)]


def demo() -> None:
    svc = DictionaryService()
    print(f"Loaded {len(svc.store.entries):,} dictionary words "
          f"(TH {len(svc.store.by_lang['th']):,}, EN {len(svc.store.by_lang['en']):,})")
    for query, level in [("สวัสดี", "safe"), ("ครับ", "slang"), ("เทพ", "slang"),
                         ("lit", "slang"), ("rizz", "slang"), ("kiss", "mature"),
                         ("coffee", "safe")]:
        print(f"\n--- query={query!r} level={level} ---")
        for r in svc.search(query, level=level, limit=5):
            print(f"  {r['lang']:2} {r['word']:18} [{r['source']}/{r['level']}/{r['match']}] {r['note']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        demo()
