import json
import os
import time
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone

from rag.store import VAR


def langfuse_client():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    from langfuse import get_client
    return get_client()


@contextmanager
def observation(name: str, data: dict):
    client = langfuse_client()
    scope = (client.start_as_current_observation(as_type="span", name=name, input=data)
             if client else nullcontext(None))
    with scope as span:
        yield span


class Audit:
    def __init__(self):
        self.run_id = str(uuid.uuid4())
        self.events = []

    def record(self, stage: str, data: dict):
        self.events.append({
            "stage": stage, "time": datetime.now(timezone.utc).isoformat(), "data": data
        })

    @contextmanager
    def stage(self, name: str, inputs: dict):
        start = time.perf_counter()
        with observation(name, inputs) as span:
            result = {}
            try:
                yield result
            except Exception as exc:
                result["error"] = str(exc)
                raise
            finally:
                self.record(name, {
                    "input": inputs, "output": result,
                    "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
                })
                if span:
                    span.update(output=result)

    def save(self):
        VAR.mkdir(exist_ok=True)
        with (VAR / "traces.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"run_id": self.run_id, "events": self.events},
                                  ensure_ascii=False) + "\n")
