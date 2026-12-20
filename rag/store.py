import re
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parent.parent
VAR = ROOT / "var"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION = "mayak_knowledge"
DIMENSION = 384


def load_chunks(path: Path = ROOT / "data/knowledge.md") -> list[dict]:
    """Каждый раздел с явным идентификатором становится чанком."""
    content = path.read_text(encoding="utf-8")
    sections = re.split(r"^## \[([a-z0-9_-]+)\] (.+)$", content, flags=re.M)
    chunks = []
    seen = set()
    for i in range(1, len(sections), 3):
        source_id, title, body = sections[i:i + 3]
        if source_id in seen:
            raise ValueError(f"Повторный ID источника: {source_id}")
        seen.add(source_id)
        body = body.strip()
        if not body:
            raise ValueError(f"Пустой раздел: {source_id}")
        # Ограничиваем длину, сохраняя предложения целиком.
        parts, current = [], ""
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            if current and len(current) + len(sentence) + 1 > 700:
                parts.append(current)
                current = ""
            current = f"{current} {sentence}".strip()
        if current:
            parts.append(current)
        for number, part in enumerate(parts):
            chunk_id = f"{source_id}:{number}"
            chunks.append({
                "chunk_id": chunk_id, "source_id": source_id, "title": title,
                "text": part, "file": path.name,
                "point_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"mayak/{chunk_id}")),
            })
    if not chunks:
        raise ValueError("В базе знаний нет разделов")
    return chunks


class Store:
    def __init__(self):
        from fastembed import TextEmbedding

        VAR.mkdir(exist_ok=True)
        self.encoder = TextEmbedding(model_name=MODEL, cache_dir=str(VAR / "models"))
        self.client = QdrantClient(path=str(VAR / "qdrant"))

    def close(self):
        self.client.close()

    def vector(self, text: str) -> list[float]:
        return next(iter(self.encoder.embed([text]))).tolist()

    def ingest(self) -> int:
        chunks = load_chunks()
        vectors = list(self.encoder.embed([f"{c['title']}. {c['text']}" for c in chunks]))
        if any(len(v) != DIMENSION for v in vectors):
            raise ValueError("Размерность эмбеддинга не совпадает с конфигурацией")
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION, vectors_config=models.VectorParams(size=DIMENSION, distance=models.Distance.COSINE)
        )
        self.client.upsert(COLLECTION, points=[
            models.PointStruct(id=c["point_id"], vector=v.tolist(), payload={
                k: value for k, value in c.items() if k != "point_id"
            }) for c, v in zip(chunks, vectors, strict=True)
        ], wait=True)
        return len(chunks)

    def search(self, query: str, k: int) -> list[dict]:
        if not self.client.collection_exists(COLLECTION):
            raise RuntimeError("Сначала выполните команду ingest")
        result = self.client.query_points(
            COLLECTION, query=self.vector(query), limit=k, with_payload=True
        )
        return [{**p.payload, "score": round(float(p.score), 6)} for p in result.points]
