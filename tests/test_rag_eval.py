import json
from pathlib import Path

from rag.config import RagConfig
from rag.evaluate import evaluate_pipeline, hit_at_k, load_eval_rows, mrr, ndcg_at_k, recall_at_k
from rag.pipeline import RagPipeline
from retrieval import Document


def test_retrieval_metrics_math():
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d"}
    assert recall_at_k(ranked, relevant, 4) == 1.0
    assert recall_at_k(ranked, relevant, 1) == 0.0
    assert hit_at_k(ranked, relevant, 2) == 1.0
    assert mrr(ranked, relevant) == 0.5
    assert 0.0 < ndcg_at_k(ranked, relevant, 4) <= 1.0
    assert mrr(ranked, {"z"}) == 0.0
    assert ndcg_at_k(ranked, set(), 4) == 0.0


def _pipeline() -> RagPipeline:
    docs = [
        Document(id="v4", text="insept V4 has a 2048 token context window.", metadata={"title": "V4"}),
        Document(id="curry", text="Green curry uses coconut milk.", metadata={"title": "Curry"}),
    ]
    cfg = RagConfig(embedding_backend="hash", top_k=2, candidate_k=2, rerank="none")
    return RagPipeline.from_documents(docs, cfg)


def test_evaluate_pipeline_end_to_end(tmp_path: Path):
    pipe = _pipeline()
    rows = [
        {"id": "q1", "question": "What is the V4 context window?", "answers": ["2048"], "relevant_ids": ["v4#0"]},
        {"id": "q2", "question": "What does green curry use?", "answers": ["coconut milk"], "relevant_ids": ["curry#0"]},
    ]
    report = evaluate_pipeline(pipe, rows)
    assert report.retrieval.n == 2
    assert report.retrieval.recall_at_k == 1.0
    assert report.retrieval.mrr == 1.0
    assert report.answer.n == 2
    assert 0.0 <= report.answer.token_f1 <= 1.0
    out = report.save(tmp_path / "report.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["retrieval"]["n"] == 2
    assert set(data) >= {"retrieval", "answer", "per_example", "note"}


def test_evaluate_without_relevant_ids_gives_zero_retrieval():
    pipe = _pipeline()
    report = evaluate_pipeline(pipe, [{"id": "q", "question": "context window?", "answers": ["2048"]}])
    assert report.retrieval.recall_at_k == 0.0


def test_load_eval_rows(tmp_path: Path):
    p = tmp_path / "eval.jsonl"
    p.write_text('{"id":"a","question":"q"}\n\n{"id":"b","question":"r"}\n', encoding="utf-8")
    rows = load_eval_rows(p)
    assert [r["id"] for r in rows] == ["a", "b"]
