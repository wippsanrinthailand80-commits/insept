#!/usr/bin/env python3
"""Bounded long-context memory + KV-cache reality planner.

Two different things are often confused:

  * A LITERAL 1M-token KV cache: stores K/V tensors for every past token.
    Memory = layers * kv_heads * head_dim * 2 (K and V) * bytes_per_element
             * context_length. For even a 0.5B model that is ~24 GB at fp16,
             ~12 GB at q8, ~6 GB at q4. This device has ~5.5 GB total RAM
             (~1.2 GB free), so a literal 1M KV cache is impossible here.

  * A LOGICAL 1M-token history: keep a small live KV window (e.g. 8k-32k
    tokens), and compress older turns into rolling summaries + user
    preference facts. That IS implementable on CPU and gives the practical
    benefit the user wants: "remember the long chat and what I like".

This module implements the logical version, plus an exact footprint planner
so the trade-off is explicit rather than hidden.
"""
from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass, field

# (layers, kv_heads, head_dim)
MODEL_SPECS = {
    "Qwen/Qwen2.5-0.5B": (24, 2, 128),
    "Qwen/Qwen2.5-1.5B": (28, 2, 128),
    "Llama-3.2-1B": (16, 4, 128),
    "Mistral-7B": (32, 8, 128),
}


def kv_bytes_per_token(spec: tuple[int, int, int], *, quant_bits: int | None = None) -> int:
    """Bytes of KV state per token. quant_bits=None means fp16 (2 bytes)."""
    layers, kv_heads, head_dim = spec
    elements = layers * kv_heads * head_dim * 2  # K and V
    return int(elements * ((quant_bits or 16) / 8))


def plan_kv(model: str, context: int = 1_000_000) -> dict:
    spec = MODEL_SPECS[model]
    out = {}
    for name, bits in (("fp16", None), ("q8", 8), ("q4", 4)):
        per = kv_bytes_per_token(spec, quant_bits=bits)
        out[name] = {
            "bytes_per_token": per,
            "kb_per_token": round(per / 1024, 1),
            "total_gb": round(per * context / 1e9, 2),
        }
    return out


def approx_tokens(text: str) -> int:
    """Cheap offline estimate (~4 chars/token) for streaming bookkeeping."""
    return max(1, math.ceil(len(text) / 4))


@dataclass
class KVCacheWindow:
    """A bounded sliding window. Evicted turns are returned for summarization."""

    capacity_tokens: int
    page_size: int = 512
    _pages: deque = field(default_factory=deque)
    _used: int = 0

    def put(self, text: str) -> list[str]:
        n = approx_tokens(text)
        self._pages.append((text, n))
        self._used += n
        evicted: list[str] = []
        while self._used > self.capacity_tokens and len(self._pages) > 1:
            old, cost = self._pages.popleft()
            self._used -= cost
            evicted.append(old)
        return evicted

    @property
    def used(self) -> int:
        return self._used

    def texts(self) -> list[str]:
        return [t for t, _ in self._pages]


# Preference patterns in Thai and English.
LIKE_RE = re.compile(
    r"(?i)\b(i\s+(really\s+)?like|i\s+love|i\s+enjoy|i\s+prefer|"
    r"my\s+favorite|i\s+like\s+the|ฉันชอบ|ฉันชอบมาก|ชอบ|รัก|ชื่นชอบ|"
    r"อยากได้|โปรด)\b"
)
DISLIKE_RE = re.compile(
    r"(?i)\b(i\s+(don'?t|do\s+not)\s+like|i\s+hate|i\s+dislike|"
    r"ไม่ชอบ|เกลียด|ไม่ถูกใจ)\b"
)
STOP = {"the", "a", "and", "ฉัน", "เธอ", "ครับ", "ค่ะ", "that", "this", "มัน", "เป็น"}


def keywords(text: str, limit: int = 6) -> list[str]:
    words = re.findall(r"[\u0E00-\u0E7F]+|[A-Za-z]{3,}", text.lower())
    seen, out = set(), []
    for w in words:
        if w in STOP or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= limit:
            break
    return out


class LongMemory:
    """Logical long-context memory: summary + likes/dislikes + live window."""

    def __init__(self, window_tokens: int = 8192, summary_sentences: int = 3,
                 max_summary_chars: int = 4000):
        self.window = KVCacheWindow(capacity_tokens=window_tokens)
        self._summary_parts: list[str] = []
        self._seen_sentences: set[str] = set()
        self.max_summary_chars = max_summary_chars
        self.likes: dict[str, int] = {}
        self.dislikes: dict[str, int] = {}
        self.summary_sentences = summary_sentences
        self.total_turns = 0
        self.total_tokens_seen = 0

    @property
    def summary(self) -> str:
        return " ".join(self._summary_parts)

    def add_turn(self, text: str) -> None:
        self.total_turns += 1
        self.total_tokens_seen += approx_tokens(text)
        if LIKE_RE.search(text):
            for k in keywords(text):
                self.likes[k] = self.likes.get(k, 0) + 1
        if DISLIKE_RE.search(text):
            for k in keywords(text):
                self.dislikes[k] = self.dislikes.get(k, 0) + 1
        for old in self.window.put(text):
            self._absorb(old)

    def _absorb(self, old_text: str) -> None:
        sentences = re.split(r"(?<=[.!?。])\s+|\n+", old_text.strip())
        scored = []
        for s in sentences:
            if not s.strip():
                continue
            score = len(keywords(s)) + (2 if LIKE_RE.search(s) else 0) + (1 if DISLIKE_RE.search(s) else 0)
            scored.append((score, s.strip()))
        picked = [s for _, s in sorted(scored, key=lambda x: -x[0])[: self.summary_sentences]]
        for s in picked:
            key = s.lower()[:120]
            if key in self._seen_sentences:
                continue
            self._seen_sentences.add(key)
            self._summary_parts.append(s)
        # Hard cap: drop oldest unique sentences so the summary cannot grow forever.
        while len(self.summary) > self.max_summary_chars and len(self._summary_parts) > 1:
            self._summary_parts.pop(0)

    def build_context(self, max_tokens: int | None = None) -> str:
        parts = []
        if self.summary:
            parts.append("SUMMARY (past conversation):\n" + self.summary)
        if self.likes:
            top = sorted(self.likes.items(), key=lambda x: -x[1])[:10]
            parts.append("USER LIKES: " + ", ".join(f"{k}({v})" for k, v in top))
        if self.dislikes:
            top = sorted(self.dislikes.items(), key=lambda x: -x[1])[:6]
            parts.append("USER DISLIKES: " + ", ".join(f"{k}({v})" for k, v in top))
        parts.append("RECENT TURNS:\n" + "\n".join(self.window.texts()))
        text = "\n\n".join(parts)
        if max_tokens is not None and approx_tokens(text) > max_tokens:
            text = text[: max_tokens * 4]
        return text

    def stats(self) -> dict:
        return {
            "total_turns": self.total_turns,
            "total_tokens_seen": self.total_tokens_seen,
            "live_window_tokens": self.window.used,
            "summary_chars": len(self.summary),
            "likes": dict(sorted(self.likes.items(), key=lambda x: -x[1])[:5]),
        }


def demo() -> None:
    print("=== Literal KV cache cost for 1,000,000 tokens ===")
    for model in MODEL_SPECS:
        p = plan_kv(model)
        print(f"{model:22} fp16={p['fp16']['total_gb']:7.2f} GB  q8={p['q8']['total_gb']:6.2f} GB  "
              f"q4={p['q4']['total_gb']:6.2f} GB")
    print("This device: ~5.5 GB total / ~1.2 GB free -> literal 1M KV is NOT possible.\n")

    print("=== Logical 1M history with bounded window ===")
    mem = LongMemory(window_tokens=4096)
    templates = [
        "I really like coffee and quiet mornings.",
        "ฉันชอบดนตรีและกาแฟมากเลย",
        "What do you think about the weather today?",
        "I dislike loud noises in the evening.",
        "Let's talk about books and movies sometime.",
    ]
    for i in range(90000):  # ~1M tokens of incoming conversation
        mem.add_turn(templates[i % len(templates)])
    s = mem.stats()
    print(f"simulated tokens: {s['total_tokens_seen']:,}")
    print(f"live KV window  : {s['live_window_tokens']:,} tokens (bounded)")
    print(f"summary chars   : {s['summary_chars']:,}")
    print(f"likes learned   : {s['likes']}")
    print("\n--- context preview ---")
    print(mem.build_context(max_tokens=600)[:1200])


if __name__ == "__main__":
    demo()
