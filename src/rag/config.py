"""Typed configuration for the V4 retrieval -> generation (RAG) pipeline."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "rag_v4.json"


@dataclass
class RagConfig:
    """Serializable config. Unknown keys are ignored so configs can evolve."""

    # ---- chunking ----
    chunk_size: int = 800          # characters per chunk
    chunk_overlap: int = 120       # characters shared between neighbours
    min_chunk_chars: int = 80      # drop tiny tail fragments

    # ---- embeddings ----
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_backend: str = "auto"   # auto | sentence-transformers | hash
    embedding_dim: int = 384          # used by the hash fallback only
    embedding_batch_size: int = 32
    query_prefix: str = "query: "     # E5 models expect these prefixes
    passage_prefix: str = "passage: "
    normalize: bool = True

    # ---- retrieval ----
    top_k: int = 6
    candidate_k: int = 24             # per-retriever pool before fusion
    fusion: str = "rrf"               # rrf | weighted
    rrf_k: int = 60
    dense_weight: float = 0.7
    bm25_weight: float = 0.3
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rerank: str = "heuristic"         # none | heuristic | cross-encoder
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # ---- prompt / context ----
    max_context_chars: int = 6000
    max_excerpt_chars: int = 1200
    require_citations: bool = True

    # ---- generation ----
    generator: str = "echo"           # echo | insept | transformers
    generator_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    generator_checkpoint: str = ""    # for generator=insept (.pt file)
    generator_tokenizer: str = ""     # for generator=insept (tokenizer.json)
    max_new_tokens: int = 256
    temperature: float = 0.0          # 0 = greedy
    load_in_4bit: bool = False
    device: str = ""                  # "" = auto

    # ---- misc ----
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path | None = None) -> "RagConfig":
        if path is None:
            return cls()
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"RAG config not found: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RagConfig":
        known = {f.name for f in fields(cls)}
        data = {k: v for k, v in raw.items() if k in known}
        if "extra" not in data:
            data["extra"] = {k: v for k, v in raw.items() if k not in known}
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return p

    def validate(self) -> "RagConfig":
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if self.top_k < 1 or self.candidate_k < self.top_k:
            raise ValueError("need candidate_k >= top_k >= 1")
        if self.fusion not in {"rrf", "weighted"}:
            raise ValueError(f"unknown fusion: {self.fusion}")
        if self.rerank not in {"none", "heuristic", "cross-encoder"}:
            raise ValueError(f"unknown rerank: {self.rerank}")
        if self.generator not in {"echo", "insept", "transformers"}:
            raise ValueError(f"unknown generator: {self.generator}")
        return self
