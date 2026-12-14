import json
from pathlib import Path

from rag.chunking import chunk_documents, load_documents
from rag.config import RagConfig


def test_load_markdown_document(tmp_path: Path):
    p = tmp_path / "guide.md"
    p.write_text("# Title\n\nFirst paragraph.\n\nSecond paragraph.", encoding="utf-8")
    docs = load_documents(p)
    assert len(docs) == 1
    assert docs[0].metadata["title"] == "Title"
    assert "Second paragraph" in docs[0].text


def test_load_jsonl_document(tmp_path: Path):
    p = tmp_path / "docs.jsonl"
    p.write_text(
        json.dumps({"id": "a", "title": "A", "text": "hello world"}) + "\n" + json.dumps({"id": "b", "content": "second"}) + "\n",
        encoding="utf-8",
    )
    docs = load_documents(p)
    assert [d.id for d in docs] == ["a", "b"]
    assert docs[1].text == "second"


def test_chunking_respects_size_and_overlap():
    text = ("word " * 2000).strip()
    docs = load_documents_from_text(text)
    chunks = chunk_documents(docs, chunk_size=400, chunk_overlap=50, min_chunk_chars=10)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 for c in chunks)
    assert all(c.id.startswith("doc#") for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunking_short_text_single_chunk():
    docs = load_documents_from_text("short text here")
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20, min_chunk_chars=1)
    assert len(chunks) == 1
    assert chunks[0].citation == "[source:doc#0]"


def test_duplicate_doc_ids_are_disambiguated():
    from retrieval import Document

    docs = [Document(id="same", text="alpha beta " * 20), Document(id="same", text="gamma delta " * 20)]
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=0, min_chunk_chars=1)
    ids = {c.doc_id for c in chunks}
    assert "same" in ids and "same-2" in ids


def test_config_roundtrip(tmp_path: Path):
    cfg = RagConfig(chunk_size=500, top_k=4, candidate_k=10)
    path = tmp_path / "cfg.json"
    cfg.save(path)
    loaded = RagConfig.load(path)
    assert loaded.chunk_size == 500
    assert loaded.top_k == 4
    assert loaded.validate() is loaded


def test_config_rejects_bad_values():
    import pytest

    with pytest.raises(ValueError):
        RagConfig(chunk_size=100, chunk_overlap=200).validate()
    with pytest.raises(ValueError):
        RagConfig(top_k=10, candidate_k=5).validate()


def load_documents_from_text(text: str):
    from retrieval import Document

    return [Document(id="doc", text=text, metadata={"title": "t"})]
