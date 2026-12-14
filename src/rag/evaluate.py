"""RAG evaluation: retrieval quality + answer-level checks.

Metrics are honest, automatic proxies — not proof of correctness. See
`scripts/rag_evaluate.py` for the CLI.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from rag._paths import ROOT_DIR  # noqa: F401
from rag.pipeline import RagAnswer, RagPipeline

try:  # reuse the project's Q&A metrics instead of duplicating them
    from evaluate_qa import abstained, exact_match, strip_citations, token_f1
except ImportError:  # pragma: no cover
    import re
    import unicodedata

    def _norm(t: str) -> str:
        t = unicodedata.normalize("NFC", t or "").lower()
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s\u0E00-\u0E7F]", " ", t)).strip()

    def exact_match(p: str, r: str) -> bool:
        return _norm(p) == _norm(r)

    def token_f1(p: str, r: str) -> float:
        from collections import Counter

        p_t, r_t = _norm(p).split(), _norm(r).split()
        if not p_t or not r_t:
            return 0.0 if (p_t or r_t) else 1.0
        common = sum((Counter(p_t) & Counter(r_t)).values())
        if not common:
            return 0.0
        prec, rec = common / len(p_t), common / len(r_t)
        return 2 * prec * rec / (prec + rec)

    def strip_citations(t: str) -> str:
        import re as _re

        return _re.sub(r"\[source:[^\]]+\]", "", t or "").strip()

    def abstained(t: str) -> bool:
        import re as _re

        return bool(_re.search(r"(?i)(don'?t know|can'?t verify|ไม่ทราบ|ไม่แน่ใจ)", t or ""))


@dataclass
class RetrievalScores:
    recall_at_k: float = 0.0
    hit_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    n: int = 0


@dataclass
class AnswerScores:
    exact_match: float = 0.0
    token_f1: float = 0.0
    abstention_rate: float = 0.0
    citation_rate: float = 0.0
    invalid_citation_rate: float = 0.0
    n: int = 0


@dataclass
class EvalReport:
    retrieval: RetrievalScores = field(default_factory=RetrievalScores)
    answer: AnswerScores = field(default_factory=AnswerScores)
    per_example: list[dict] = field(default_factory=list)
    note: str = (
        "Automatic proxies only: recall/MRR/nDCG depend on labeled relevant ids; "
        "EM/F1 do not prove factual support, calibration or safety. Review citations and outputs."
    )

    def to_dict(self) -> dict:
        return {
            "retrieval": asdict(self.retrieval),
            "answer": asdict(self.answer),
            "per_example": self.per_example,
            "note": self.note,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return p


def load_eval_rows(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"no eval rows in {path}")
    return rows


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def hit_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(ranked_ids[:k]) & relevant else 0.0


def mrr(ranked_ids: Sequence[str], relevant: set[str]) -> float:
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_pipeline(
    pipeline: RagPipeline,
    rows: Iterable[dict],
    *,
    k: int | None = None,
    answer: bool = True,
    limit: int | None = None,
) -> EvalReport:
    k = k or pipeline.cfg.top_k
    rows = list(rows)
    if limit is not None:
        rows = rows[:limit]

    r_scores = RetrievalScores()
    a_scores = AnswerScores()
    per: list[dict] = []

    for row in rows:
        question = row.get("question") or row.get("query") or row.get("prompt")
        if not question:
            continue
        relevant = set(map(str, row.get("relevant_ids") or row.get("relevant") or []))
        gold_ids = set(map(str, row.get("answer_ids") or []))  # optional chunk ids that contain the answer

        result = pipeline.answer(question, k=k) if answer else None
        ranked = [r.id for r in (result.retrieved if result else pipeline.retriever.retrieve(question, k=k))]

        r_scores.n += 1
        r_scores.recall_at_k += recall_at_k(ranked, relevant, k)
        r_scores.hit_at_k += hit_at_k(ranked, relevant, k)
        r_scores.mrr += mrr(ranked, relevant)
        r_scores.ndcg_at_k += ndcg_at_k(ranked, relevant, k)

        entry = {
            "id": row.get("id"),
            "question": question,
            "ranked_ids": ranked,
            "relevant_ids": sorted(relevant),
            "recall_at_k": round(recall_at_k(ranked, relevant, k), 4),
            "mrr": round(mrr(ranked, relevant), 4),
            "ndcg_at_k": round(ndcg_at_k(ranked, relevant, k), 4),
        }

        if result is not None:
            refs = [str(x) for x in (row.get("answers") or row.get("references") or [])]
            content = strip_citations(result.answer)
            em = any(exact_match(content, ref) for ref in refs)
            f1 = max((token_f1(content, ref) for ref in refs), default=0.0)
            a_scores.n += 1
            a_scores.exact_match += float(em)
            a_scores.token_f1 += f1
            a_scores.abstention_rate += float(abstained(result.answer))
            a_scores.citation_rate += float(bool(result.cited_ids))
            a_scores.invalid_citation_rate += float(bool(result.unknown_citations))
            entry.update(
                {
                    "answer": result.answer,
                    "exact_match": bool(em),
                    "token_f1": round(f1, 4),
                    "abstained": abstained(result.answer),
                    "cited": result.cited_ids,
                    "invalid_citations": result.unknown_citations,
                }
            )
        per.append(entry)

    if r_scores.n:
        for name in ("recall_at_k", "hit_at_k", "mrr", "ndcg_at_k"):
            setattr(r_scores, name, getattr(r_scores, name) / r_scores.n)
    if a_scores.n:
        for name in ("exact_match", "token_f1", "abstention_rate", "citation_rate", "invalid_citation_rate"):
            setattr(a_scores, name, getattr(a_scores, name) / a_scores.n)

    return EvalReport(retrieval=r_scores, answer=a_scores, per_example=per)
