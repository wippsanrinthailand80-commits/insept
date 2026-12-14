"""Hybrid retriever: BM25 + dense, fused, optionally reranked.

Retrieval happens *before* generation; this module never calls an LLM.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from rag._paths import ROOT_DIR  # noqa: F401
from rag.bm25 import BM25Index
from rag.chunking import Chunk
from rag.config import RagConfig
from rag.embeddings import Embedder, add_prefixes, get_embedder
from rag.fusion import CrossEncoderReranker, heuristic_rerank, reciprocal_rank_fusion, weighted_score_fusion
from rag.vector_store import VectorStore
from retrieval import Document, Retrieved


class HybridRetriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder,
        cfg: RagConfig,
        *,
        vectors: np.ndarray | None = None,
    ):
        self.cfg = cfg.validate()
        self.chunks: list[Chunk] = list(chunks)
        self.embedder = embedder
        self.store = VectorStore(embedder.dim)
        if self.chunks:
            if vectors is None:
                vectors = self._embed_passages([c.text for c in self.chunks])
            self.store.add(vectors, self.chunks)
        self.bm25 = BM25Index(self.chunks, k1=cfg.bm25_k1, b=cfg.bm25_b) if self.chunks else None
        self._cross_encoder: CrossEncoderReranker | None = None

    # -- construction --------------------------------------------------
    @classmethod
    def from_documents(cls, documents: Iterable[Document], cfg: RagConfig, *, embedder: Embedder | None = None) -> "HybridRetriever":
        from rag.chunking import chunk_documents

        cfg = cfg.validate()
        chunks = chunk_documents(
            list(documents),
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            min_chunk_chars=cfg.min_chunk_chars,
        )
        if not chunks:
            raise ValueError("no chunks produced")
        return cls(chunks, embedder or get_embedder(cfg), cfg)

    @classmethod
    def load(cls, directory: str | Path, cfg: RagConfig, *, embedder: Embedder | None = None) -> "HybridRetriever":
        d = Path(directory)
        store = VectorStore.load(d)
        meta_path = d / "retriever.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not cfg.embedding_model and meta.get("embedding_model"):
                cfg.embedding_model = str(meta["embedding_model"])
        return cls(store.chunks, embedder or get_embedder(cfg), cfg, vectors=store._vectors)

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        self.store.save(d)
        meta = {
            "embedding_model": getattr(self.embedder, "model_name", self.embedder.name),
            "embedding_backend": self.embedder.name,
            "dim": self.embedder.dim,
            "chunks": len(self.chunks),
            "chunk_size": self.cfg.chunk_size,
            "chunk_overlap": self.cfg.chunk_overlap,
        }
        (d / "retriever.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return d

    # -- indexing helpers ---------------------------------------------
    def _embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self.embedder.encode(
            add_prefixes(texts, self.cfg.passage_prefix),
            batch_size=self.cfg.embedding_batch_size,
            is_query=False,
        )

    def _embed_query(self, query: str) -> np.ndarray:
        vec = self.embedder.encode(
            add_prefixes([query], self.cfg.query_prefix),
            batch_size=1,
            is_query=True,
        )
        return vec[0]

    # -- retrieval -----------------------------------------------------
    def retrieve(self, query: str, *, k: int | None = None, candidates: int | None = None) -> list[Retrieved]:
        if not self.chunks or not query.strip():
            return []
        k = k or self.cfg.top_k
        pool = min(candidates or self.cfg.candidate_k, len(self.chunks))

        dense_hits = self.store.search(self._embed_query(query), k=pool)
        dense_ranked = [(self._index_of(chunk), score) for score, chunk in dense_hits]
        rankings = [dense_ranked]
        weights = [self.cfg.dense_weight]

        if self.bm25 is not None and self.cfg.bm25_weight > 0:
            lexical = self.bm25.search(query, k=pool)
            rankings.append(lexical)
            weights.append(self.cfg.bm25_weight)
        else:
            weights = [1.0]

        if len(rankings) == 1:
            fused = rankings[0]
        elif self.cfg.fusion == "rrf":
            fused = reciprocal_rank_fusion(rankings, k=self.cfg.rrf_k, weights=weights)
        else:
            fused = weighted_score_fusion(rankings, weights=weights)

        fused = self._apply_rerank(query, fused)
        results: list[Retrieved] = []
        for idx, score in fused[:k]:
            chunk = self.chunks[idx]
            results.append(
                Retrieved(
                    id=chunk.id,
                    text=chunk.text,
                    score=float(score),
                    metadata=dict(chunk.metadata),
                    citation=chunk.citation,
                )
            )
        return results

    def _apply_rerank(self, query: str, fused: list[tuple[int, float]]) -> list[tuple[int, float]]:
        if self.cfg.rerank == "none" or not fused:
            return fused
        pool = fused[: self.cfg.candidate_k]
        if self.cfg.rerank == "heuristic":
            return heuristic_rerank(query, pool, self.chunks)
        if self._cross_encoder is None:
            try:
                self._cross_encoder = CrossEncoderReranker(self.cfg.rerank_model, device=self.cfg.device or None)
            except Exception as exc:
                print(f"[rag] cross-encoder unavailable ({exc}); falling back to heuristic rerank")
                return heuristic_rerank(query, pool, self.chunks)
        return self._cross_encoder.rerank(query, pool, self.chunks)

    def _index_of(self, chunk: Chunk) -> int:
        try:
            return self._index_cache[chunk.id]
        except AttributeError:
            self._index_cache = {c.id: i for i, c in enumerate(self.chunks)}
            return self._index_cache[chunk.id]
        except KeyError:
            raise KeyError(f"chunk {chunk.id} not in retriever index")

    def __len__(self) -> int:
        return len(self.chunks)
