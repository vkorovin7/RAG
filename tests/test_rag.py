from rag.evaluation import load_cases, scores
from rag.store import load_chunks


def test_dataset_references_existing_sources():
    chunks = load_chunks()
    sources = {c["source_id"] for c in chunks}
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    assert all(set(case["relevant"]) <= sources for case in load_cases())


def test_metrics_deduplicate_sources():
    result = scores(["wrong", "returns", "returns"], ["returns"], 3)
    assert result["recall"] == 1
    assert result["precision"] == 1 / 3
    assert result["reciprocal_rank"] == 0.5


def test_abstention():
    assert scores([], [], 3)["correct_abstention"] == 1
    assert scores(["returns"], [], 3)["correct_abstention"] == 0


def test_persistent_dialogue(tmp_path, monkeypatch):
    import rag.pipeline as pipeline
    import rag.observability as observability

    monkeypatch.setattr(pipeline, "VAR", tmp_path)
    monkeypatch.setattr(observability, "VAR", tmp_path)
    monkeypatch.setattr(observability, "langfuse_client", lambda: None)

    class FakeStore:
        def search(self, query, k):
            return [{"chunk_id": "returns:0", "source_id": "returns",
                     "text": "Возврат в течение 14 дней.", "score": 0.9}]

    first = pipeline.ask(FakeStore(), "Как вернуть покупку?", "thread-a")
    second = pipeline.ask(FakeStore(), "А сколько дней?", "thread-a")
    other = pipeline.ask(FakeStore(), "А сколько дней?", "thread-b")
    assert "[returns:0]" in first["answer"]
    assert "Как вернуть покупку?" in second["retrieval_query"]
    assert other["retrieval_query"] == "А сколько дней?"
    assert (tmp_path / "traces.jsonl").exists()
