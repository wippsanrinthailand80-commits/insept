"""Score fusion + reranking for hybrid retrieval."""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from rag._paths import ROOT_DIR  # noqa: F401
from rag.chunking import Chunk
from retrieval import tokenize


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[tuple[int, float]]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Standard RRF: score = sum(weight / (k + rank)). Ranks are 1-based."""
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    fused: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, (idx, _score) in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


def weighted_score_fusion(
    rankings: Sequence[Sequence[tuple[int, float]]],
    *,
    weights: Sequence[float],
) -> list[tuple[int, float]]:
    """Min-max normalize each ranking, then weighted-sum the scores."""
    weights = list(weights)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    fused: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        if not ranking:
            continue
        values = [s for _, s in ranking]
        lo, hi = min(values), max(values)
        span = (hi - lo) or 1.0
        for idx, score in ranking:
            fused[idx] = fused.get(idx, 0.0) + weight * (score - lo) / span
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


_PHRASE_RE = re.compile(r"\s+")


def heuristic_rerank(query: str, candidates: Sequence[tuple[int, float]], chunks: Sequence[Chunk]) -> list[tuple[int, float]]:
    """Cheap, dependency-free reranker.

    Combines the fused retrieval score with query-term coverage and a bonus for
    exact query phrases / title matches. Not a learned cross-encoder; documented
    as heuristic on purpose.
    """
    qterms = set(tokenize(query))
    compact_q = _PHRASE_RE.sub(" ", query.lower()).strip()
    scored: list[tuple[int, float]] = []
    for idx, base in candidates:
        chunk = chunks[idx]
        text_terms = set(tokenize(chunk.text))
        coverage = (len(qterms & text_terms) / len(qterms)) if qterms else 0.0
        title = str(chunk.metadata.get("title", "")).lower()
        title_terms = set(tokenize(title))
        title_bonus = 0.15 * (len(qterms & title_terms) / len(qterms)) if qterms else 0.0
        phrase_bonus = 0.1 if compact_q and compact_q in chunk.text.lower() else 0.0
        scored.append((idx, float(base) + 0.5 * coverage + title_bonus + phrase_bonus))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored


class CrossEncoderReranker:
    """Optional learned reranker (sentence-transformers CrossEncoder)."""

    def __init__(self, model_name: str, *, device: str | None = None):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise ImportError("install sentence-transformers for cross-encoder reranking") from exc
        self.model = CrossEncoder(model_name, device=device or None)
        self.name = f"cross-encoder:{model_name}"

    def rerank(self, query: str, candidates: Sequence[tuple[int, float]], chunks: Sequence[Chunk]) -> list[tuple[int, float]]:
        if not candidates:
            return []
        pairs = [(query, chunks[idx].text) for idx, _ in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        out = [(idx, float(score)) for (idx, _), score in zip(candidates, scores)]
        out.sort(key=lambda x: (-x[1], x[0]))
        return out
