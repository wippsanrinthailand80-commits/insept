import numpy as np
import pytest

from rag.bm25 import BM25Index
from rag.chunking import Chunk
from rag.config import RagConfig
from rag.fusion import heuristic_rerank, reciprocal_rank_fusion
from rag.retriever import HybridRetriever
from retrieval import Document


def _corpus() -> list[Document]:
    return [
        Document(id="thai-v4", text="insept V4 ใช้ context length 2048 tokens และมี 12 layers", metadata={"title": "V4"}),
        Document(id="rag", text="The RAG pipeline fuses BM25 and dense retrieval with Reciprocal Rank Fusion.", metadata={"title": "RAG"}),
        Document(id="cook", text="Thai green curry recipe with coconut milk and basil.", metadata={"title": "Curry"}),
    ]


def _cfg(**kw) -> RagConfig:
    base = dict(embedding_backend="hash", top_k=3, candidate_k=3, rerank="none")
    base.update(kw)
    return RagConfig(**base)


def test_bm25_ranks_lexical_match_first():
    chunks = [Chunk(id=f"c{i}", doc_id=f"d{i}", text=d.text, chunk_index=0) for i, d in enumerate(_corpus())]
    index = BM25Index(chunks)
    hits = index.search("Reciprocal Rank Fusion", k=2)
    assert hits and chunks[hits[0][0]].id == "c1"


def test_rrf_prefers_documents_ranked_by_both():
    dense = [(0, 0.9), (1, 0.8), (2, 0.7)]
    lexical = [(1, 12.0), (0, 8.0)]
    fused = reciprocal_rank_fusion([dense, lexical], k=60)
    order = [idx for idx, _ in fused]
    assert order[0] in (0, 1) and 2 in order


def test_hybrid_retrieve_returns_citations():
    retriever = HybridRetriever.from_documents(_corpus(), _cfg())
    results = retriever.retrieve("context length ของ V4", k=2)
    assert results
    assert results[0].citation == f"[source:{results[0].id}]"
    assert any(r.id.startswith("thai-v4") for r in results)


def test_hybrid_retrieve_english():
    retriever = HybridRetriever.from_documents(_corpus(), _cfg())
    results = retriever.retrieve("Which fusion method does RAG use?", k=2)
    assert results[0].id.startswith("rag")


def test_retriever_save_and_load(tmp_path):
    cfg = _cfg()
    retriever = HybridRetriever.from_documents(_corpus(), cfg)
    retriever.save(tmp_path / "idx")
    loaded = HybridRetriever.load(tmp_path / "idx", cfg)
    assert len(loaded) == len(retriever)
    assert loaded.retrieve("curry", k=1)[0].id.startswith("cook")


def test_missing_chunk_raises():
    retriever = HybridRetriever.from_documents(_corpus(), _cfg())
    other = Chunk(id="nope", doc_id="nope", text="x", chunk_index=0)
    with pytest.raises(KeyError):
        retriever._index_of(other)


def test_heuristic_rerank_boosts_coverage():
    chunks = [
        Chunk(id="a", doc_id="a", text="nothing relevant here", chunk_index=0),
        Chunk(id="b", doc_id="b", text="context length is 2048 tokens", chunk_index=0),
    ]
    out = heuristic_rerank("context length", [(0, 1.0), (1, 0.5)], chunks)
    assert out[0][0] == 1


def test_empty_retriever_returns_nothing():
    retriever = HybridRetriever([], __import__("rag.embeddings", fromlist=["HashEmbedder"]).HashEmbedder(16), _cfg())
    assert retriever.retrieve("anything") == []
