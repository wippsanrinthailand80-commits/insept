import numpy as np

from rag.chunking import Chunk
from rag.config import RagConfig
from rag.generator import EchoGenerator
from rag.pipeline import RagPipeline, check_citations
from rag.retriever import HybridRetriever
from retrieval import Document, Retrieved


def _docs() -> list[Document]:
    return [
        Document(id="v4", text="insept V4 uses a 2048 token context window and 12 layers.", metadata={"title": "V4"}),
        Document(id="curry", text="Green curry uses coconut milk, basil and chili.", metadata={"title": "Curry"}),
    ]


def _cfg(**kw) -> RagConfig:
    base = dict(embedding_backend="hash", top_k=2, candidate_k=2, rerank="none", max_new_tokens=64)
    base.update(kw)
    return RagConfig(**base)


class StaticGenerator:
    name = "static"

    def __init__(self, text: str):
        self.text = text

    def generate(self, messages, *, max_new_tokens=256, temperature=0.0):
        return self.text


def test_echo_abstains_without_context():
    answer = EchoGenerator().generate([{"role": "system", "content": "no sources"}, {"role": "user", "content": "hi"}])
    assert "cannot verify" in answer


def test_pipeline_answer_quotes_context_with_citation():
    pipe = RagPipeline.from_documents(_docs(), _cfg())
    result = pipe.answer("What context window does V4 use?")
    assert "2048" in result.answer
    assert result.cited_ids and not result.unknown_citations
    assert result.retrieved


def test_pipeline_detects_unknown_citations():
    pipe = RagPipeline.from_documents(_docs(), _cfg(), generator=StaticGenerator("Answer [source:does-not-exist]"))
    result = pipe.answer("anything")
    assert result.unknown_citations == ["does-not-exist"]


def test_pipeline_save_load(tmp_path):
    cfg = _cfg()
    pipe = RagPipeline.from_documents(_docs(), cfg)
    pipe.save(tmp_path / "idx")
    loaded = RagPipeline.load(tmp_path / "idx", cfg)
    assert len(loaded.retriever) == len(pipe.retriever)
    assert "2048" in loaded.answer("context window?").answer


def test_check_citations_dedupes():
    retrieved = [
        Retrieved(id="a", text="x", score=1.0, metadata={}, citation="[source:a]"),
        Retrieved(id="b", text="y", score=0.5, metadata={}, citation="[source:b]"),
    ]
    cited, unknown = check_citations("one [source:a] two [source:a] three [source:z]", retrieved)
    assert cited == ["a", "a", "z"]
    assert unknown == ["z"]


def test_to_dict_shape():
    pipe = RagPipeline.from_documents(_docs(), _cfg())
    payload = pipe.answer("curry ingredients").to_dict()
    assert {"question", "answer", "retrieved", "cited_ids", "latency_s"} <= payload.keys()
    assert isinstance(payload["retrieved"], list)
