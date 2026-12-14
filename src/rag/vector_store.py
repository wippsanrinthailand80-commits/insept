"""Persistable vector store: numpy exact cosine search, optional FAISS backend."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from rag.chunking import Chunk

VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.jsonl"
META_FILE = "store.json"


class VectorStore:
    """Cosine-similarity store over normalized vectors.

    FAISS `IndexFlatIP` is used when installed; otherwise a vectorized numpy
    matmul (which is exact and fast enough for the demo corpora) is used.
    """

    def __init__(self, dim: int, *, backend: str = "auto"):
        self.dim = int(dim)
        self.chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        self._faiss = None
        self.backend = "numpy"
        if backend in {"auto", "faiss"}:
            try:
                import faiss  # type: ignore

                self._faiss = faiss
                self.backend = "faiss"
            except ImportError:
                if backend == "faiss":
                    raise

    # -- mutation ------------------------------------------------------
    def add(self, vectors: np.ndarray, chunks: Sequence[Chunk]) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError(f"shape mismatch: vectors={vectors.shape} chunks={len(chunks)}")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        if self._vectors is None:
            self._vectors = vectors.copy()
        else:
            self._vectors = np.vstack([self._vectors, vectors])
        self.chunks.extend(chunks)
        self._rebuild_faiss()

    def _rebuild_faiss(self) -> None:
        if self._faiss is None or self._vectors is None:
            return
        index = self._faiss.IndexFlatIP(self.dim)
        index.add(self._vectors)
        self._faiss_index = index

    # -- search --------------------------------------------------------
    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[float, Chunk]]:
        if not self.chunks or k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        k = min(k, len(self.chunks))
        if self._faiss is not None and getattr(self, "_faiss_index", None) is not None:
            scores, ids = self._faiss_index.search(q, k)
            return [(float(scores[0][i]), self.chunks[int(ids[0][i])]) for i in range(k)]
        assert self._vectors is not None
        sims = (self._vectors @ q.T).ravel()
        order = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.chunks[int(i)]) for i in order]

    # -- persistence ---------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        if self._vectors is not None:
            np.save(d / VECTORS_FILE, self._vectors)
        with (d / CHUNKS_FILE).open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        meta = {"dim": self.dim, "count": len(self.chunks), "backend": "numpy"}
        (d / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return d

    @classmethod
    def load(cls, directory: str | Path, *, backend: str = "auto") -> "VectorStore":
        d = Path(directory)
        meta_path = d / META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(f"not a vector store directory: {d}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(int(meta["dim"]), backend=backend)
        chunks = [
            Chunk.from_dict(json.loads(line))
            for line in (d / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vectors_path = d / VECTORS_FILE
        vectors = np.load(vectors_path).astype(np.float32) if vectors_path.exists() else np.zeros((0, store.dim), np.float32)
        if len(chunks):
            if vectors.shape[0] != len(chunks):
                raise ValueError(f"{d}: vectors {vectors.shape[0]} != chunks {len(chunks)}")
            store.add(vectors, chunks)
        return store

    def __len__(self) -> int:
        return len(self.chunks)
