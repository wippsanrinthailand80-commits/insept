"""End-to-end RAG pipeline: retrieve -> build prompt -> text-to-text generate."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from rag._paths import ROOT_DIR  # noqa: F401
from rag.config import RagConfig
from rag.generator import TextGenerator, load_generator
from rag.prompt import build_messages
from rag.retriever import HybridRetriever
from retrieval import Document, Retrieved


@dataclass
class RagAnswer:
    question: str
    answer: str
    retrieved: list[Retrieved] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    unknown_citations: list[str] = field(default_factory=list)
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "cited_ids": self.cited_ids,
            "unknown_citations": self.unknown_citations,
            "latency_s": round(self.latency_s, 3),
            "retrieved": [
                {"id": r.id, "score": round(r.score, 4), "citation": r.citation, "text": r.text[:400]}
                for r in self.retrieved
            ],
        }


class RagPipeline:
    def __init__(self, retriever: HybridRetriever, generator: TextGenerator, cfg: RagConfig):
        self.retriever = retriever
        self.generator = generator
        self.cfg = cfg.validate()

    # -- construction --------------------------------------------------
    @classmethod
    def from_documents(cls, documents: Iterable[Document], cfg: RagConfig, *, generator: TextGenerator | None = None) -> "RagPipeline":
        retriever = HybridRetriever.from_documents(documents, cfg)
        return cls(retriever, generator or load_generator(cfg), cfg)

    @classmethod
    def load(cls, directory: str | Path, cfg: RagConfig, *, generator: TextGenerator | None = None) -> "RagPipeline":
        retriever = HybridRetriever.load(directory, cfg)
        return cls(retriever, generator or load_generator(cfg), cfg)

    def save(self, directory: str | Path) -> Path:
        return self.retriever.save(directory)

    # -- inference -----------------------------------------------------
    def answer(self, question: str, *, k: int | None = None, max_new_tokens: int | None = None, temperature: float | None = None) -> RagAnswer:
        t0 = time.time()
        retrieved = self.retriever.retrieve(question, k=k)
        messages = build_messages(question, retrieved, self.cfg)
        text = self.generator.generate(
            messages,
            max_new_tokens=max_new_tokens if max_new_tokens is not None else self.cfg.max_new_tokens,
            temperature=self.cfg.temperature if temperature is None else temperature,
        )
        cited, unknown = check_citations(text, retrieved)
        return RagAnswer(
            question=question,
            answer=text,
            retrieved=retrieved,
            cited_ids=cited,
            unknown_citations=unknown,
            latency_s=time.time() - t0,
        )

    def stream_answer(self, question: str):
        """Yield (answer, retrieved) once; placeholder for token streaming."""
        result = self.answer(question)
        yield result.answer, result.retrieved


def check_citations(answer: str, retrieved: Sequence[Retrieved]) -> tuple[list[str], list[str]]:
    """Citation-ID integrity only (does not prove factual support)."""
    from grounding import cited_ids

    available = {r.id for r in retrieved}
    cited = cited_ids(answer)
    unknown = [c for c in cited if c not in available]
    return cited, unknown


def load_jsonl_documents(path: str | Path, *, text_key: str = "text", id_key: str = "id") -> list[Document]:
    docs: list[Document] = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        docs.append(
            Document(
                id=str(row.get(id_key, f"doc-{i}")),
                text=str(row[text_key]),
                metadata={k: v for k, v in row.items() if k not in {text_key, id_key} and isinstance(v, (str, int, float, bool))},
            )
        )
    return docs
