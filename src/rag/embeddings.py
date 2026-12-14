"""Embedding backends for RAG.

Two backends:
* ``sentence-transformers`` — real multilingual dense embeddings (Colab / GPU).
* ``hash`` — deterministic hashing-trick vectors, no model download, no torch.
  Used for tests, offline demos and as a graceful fallback.

Both return L2-normalized float32 matrices so cosine similarity is a dot product.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

import numpy as np

from rag._paths import ROOT_DIR  # noqa: F401
from rag.config import RagConfig

_WORD_RE = re.compile(r"[a-z0-9]+|[\u0E00-\u0E7F]")


class Embedder(Protocol):
    dim: int
    name: str

    def encode(self, texts: Sequence[str], *, batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


class HashEmbedder:
    """Character n-gram hashing embedder (deterministic, torch-free).

    Thai benefits from character n-grams, English from words. Signed hashing
    (the "hashing trick") keeps collisions roughly unbiased.
    """

    def __init__(self, dim: int = 384, *, ngram_range: tuple[int, int] = (2, 4), seed: int = 42):
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.dim = dim
        self.name = f"hash-{dim}"
        self._ngrams = ngram_range
        self._seed = seed

    def encode(self, texts: Sequence[str], *, batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token, weight in self._features(text or "").items():
                bucket, sign = self._bucket(token)
                out[row, bucket] += sign * weight
        return _l2_normalize(out)

    # -- internals -----------------------------------------------------
    def _features(self, text: str) -> dict[str, float]:
        feats: dict[str, float] = {}
        words = _WORD_RE.findall(text.lower())
        for w in words:
            feats[f"w:{w}"] = feats.get(f"w:{w}", 0.0) + 1.0
        # Character n-grams over a whitespace-collapsed string (Thai has no spaces).
        compact = re.sub(r"\s+", " ", text.lower()).strip()
        lo, hi = self._ngrams
        for n in range(lo, hi + 1):
            for i in range(0, max(0, len(compact) - n + 1)):
                gram = compact[i : i + n]
                if gram.strip():
                    feats[f"g:{gram}"] = feats.get(f"g:{gram}", 0.0) + 0.5 / n
        # Length control so long docs do not dominate.
        total = sum(feats.values()) or 1.0
        return {k: v / math.sqrt(total) for k, v in feats.items()}

    def _bucket(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(f"{self._seed}:{token}".encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)


class SentenceTransformerEmbedder:
    """Wrapper around `sentence-transformers` (multilingual models)."""

    def __init__(self, model_name: str, *, device: str | None = None, normalize: bool = True):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - Colab installs this
            raise ImportError(
                "sentence-transformers is not installed. Run `pip install sentence-transformers` "
                "or set embedding_backend='hash'."
            ) from exc
        self.model_name = model_name
        self.name = f"st:{model_name}"
        self.model = SentenceTransformer(model_name, device=device or None)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.normalize = normalize

    def encode(self, texts: Sequence[str], *, batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        vecs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(cfg: RagConfig) -> Embedder:
    """Build the configured embedder, falling back to hash when unavailable."""
    backend = cfg.embedding_backend.lower()
    if backend == "hash":
        return HashEmbedder(cfg.embedding_dim, seed=cfg.seed)
    if backend in {"auto", "sentence-transformers", "st"}:
        try:
            return SentenceTransformerEmbedder(cfg.embedding_model, device=cfg.device or None, normalize=cfg.normalize)
        except Exception as exc:  # missing dep, offline model, no disk space
            if backend != "auto":
                raise
            print(f"[rag] sentence-transformers unavailable ({exc.__class__.__name__}: {exc}); using hash embedder")
            return HashEmbedder(cfg.embedding_dim, seed=cfg.seed)
    raise ValueError(f"unknown embedding_backend: {cfg.embedding_backend}")


def add_prefixes(texts: Sequence[str], prefix: str) -> list[str]:
    """E5-style instruction prefixes; harmless for models that ignore them."""
    if not prefix:
        return list(texts)
    return [f"{prefix}{t}" for t in texts]
