"""Efficient BM25 over chunks, reusing the project's Thai/English tokenizer."""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

from rag._paths import ROOT_DIR  # noqa: F401
from rag.chunking import Chunk
from retrieval import tokenize


class BM25Index:
    """Okapi BM25 with precomputed document stats (unlike the per-query version
    in `src/retrieval.py`, this scales to a few thousand chunks)."""

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = float(k1)
        self.b = float(b)
        self._tokens: list[list[str]] = [tokenize(c.text) for c in self.chunks]
        self._lens = [len(t) for t in self._tokens]
        self._avgdl = (sum(self._lens) / len(self._lens)) if self._lens else 0.0
        self._tf: list[Counter] = [Counter(t) for t in self._tokens]
        df: Counter = Counter()
        for toks in self._tokens:
            df.update(set(toks))
        self._df = df
        self._n = len(self._tokens)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Return (chunk_index, score) sorted by score descending."""
        if not self._n or k <= 0:
            return []
        qterms = set(tokenize(query))
        if not qterms:
            return []
        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self._tf):
            if not tf:
                continue
            dl = self._lens[idx]
            score = 0.0
            for term in qterms:
                freq = tf.get(term)
                if not freq:
                    continue
                idf = math.log(1.0 + (self._n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1e-9))
                score += idf * freq * (self.k1 + 1.0) / denom
            if score > 0.0:
                scores.append((idx, score))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:k]

    def __len__(self) -> int:
        return self._n
