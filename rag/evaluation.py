import json
from pathlib import Path

from rag.observability import Audit
from rag.pipeline import DEFAULT_THRESHOLD, retrieve
from rag.store import MODEL, ROOT, Store

DATASET = "mayak-vector-search-v1"


def load_cases() -> list[dict]:
    return json.loads((ROOT / "data/evaluation.json").read_text(encoding="utf-8"))


def scores(ids: list[str], relevant: list[str], k: int) -> dict:
    # Оценка на уровне источников. Повторные чанки не увеличивают число попаданий.
    ranked = list(dict.fromkeys(ids))[:k]
    truth = set(relevant)
    hits = len(set(ranked) & truth)
    first = next((i for i, source in enumerate(ranked, 1) if source in truth), None)
    return {
        "recall": hits / len(truth) if truth else None,
        "precision": hits / k if truth else None,
        "reciprocal_rank": (1 / first if first else 0.0) if truth else None,
        "hit": float(bool(hits)) if truth else None,
        "correct_abstention": float(not ranked) if not truth else None,
    }


def evaluate(store: Store, k: int, threshold: float, output: Path) -> dict:
    rows = []
    for case in load_cases():
        audit = Audit()
        try:
            with audit.stage("rag.evaluate", {"case_id": case["id"]}) as root:
                chunks, selected = retrieve(store, case["question"], k, threshold, audit)
                ids = [c["source_id"] for c in selected]
                metric = scores(ids, case["relevant"], k)
                root.update(metric)
                rows.append({**case, "run_id": audit.run_id, "retrieved": chunks,
                             "selected_sources": ids, "metrics": metric})
        finally:
            audit.save()
    keys = list(rows[0]["metrics"])
    averages = {}
    for key in keys:
        values = [r["metrics"][key] for r in rows if r["metrics"][key] is not None]
        averages[key] = sum(values) / len(values) if values else None
    report = {"model": MODEL, "k": k, "threshold": threshold, "cases": len(rows),
              "averages": averages, "rows": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def sync_dataset(client):
    client.create_dataset(name=DATASET, description="Разметка релевантных источников базы «Маяк»")
    for case in load_cases():
        client.create_dataset_item(
            dataset_name=DATASET, id=f"mayak-vector-v1-{case['id']}",
            input={"question": case["question"]},
            expected_output={"relevant": case["relevant"]},
        )


def remote_experiment(client, store: Store, k: int, threshold: float):
    dataset = client.get_dataset(name=DATASET)

    def task(*, item, **kwargs):
        audit = Audit()
        try:
            with audit.stage("rag.experiment", item.input) as root:
                chunks, selected = retrieve(store, item.input["question"], k, threshold, audit)
                output = {"sources": [c["source_id"] for c in selected],
                          "chunks": chunks}
                root["sources"] = output["sources"]
                return output
        finally:
            audit.save()

    from langfuse import Evaluation

    def evaluate_metrics(*, output, expected_output=None, **kwargs):
        values = scores(output["sources"], (expected_output or {}).get("relevant", []), k)
        return [Evaluation(name=f"{name}@{k}", value=value)
                for name, value in values.items() if value is not None]

    return dataset.run_experiment(name="Qdrant retrieval", task=task,
                                  evaluators=[evaluate_metrics], max_concurrency=1)
