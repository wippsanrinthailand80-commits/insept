from pathlib import Path

import numpy as np
import pytest

from rag.chunking import Chunk
from rag.vector_store import VectorStore


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(id=f"c{i}", doc_id="d", text=f"text number {i}", chunk_index=i) for i in range(n)]


def _normalized(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(norms == 0, 1, norms)


def test_search_returns_nearest_chunk():
    store = VectorStore(dim=4)
    vecs = _normalized(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32))
    store.add(vecs, _chunks(3))
    hits = store.search(np.array([0.9, 0.1, 0, 0], dtype=np.float32), k=2)
    assert hits[0][1].id == "c0"
    assert len(hits) == 2
    assert hits[0][0] >= hits[1][0]


def test_add_validates_shapes():
    store = VectorStore(dim=3)
    with pytest.raises(ValueError):
        store.add(np.zeros((2, 3), dtype=np.float32), _chunks(3))
    with pytest.raises(ValueError):
        store.add(np.zeros((1, 5), dtype=np.float32), _chunks(1))


def test_save_and_load_roundtrip(tmp_path: Path):
    store = VectorStore(dim=3)
    vecs = _normalized(np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
    store.add(vecs, _chunks(2))
    store.save(tmp_path / "idx")

    loaded = VectorStore.load(tmp_path / "idx")
    assert len(loaded) == 2
    hits = loaded.search(np.array([0, 1, 0], dtype=np.float32), k=1)
    assert hits[0][1].id == "c1"
    assert loaded.chunks[0].metadata == {}


def test_empty_search():
    store = VectorStore(dim=2)
    assert store.search(np.array([1, 0], dtype=np.float32)) == []
