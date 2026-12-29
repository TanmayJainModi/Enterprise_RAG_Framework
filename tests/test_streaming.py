"""Live progress endpoints: event order, failures, upload safety. No models or databases needed."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["TESTING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.api import routes
from app.api.schemas import IngestResponse
from app.main import app
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.hybrid import HybridRetriever

client = TestClient(app)

HIT = {
    "chunk_id": "c1",
    "parent_id": "p1",
    "score": 0.9,
    "child_text": "Uptime is 99.95% each month.",
    "parent_text": "Uptime is 99.95% each month.",
    "metadata": {"filename": "sla.txt", "section_title": "Uptime"},
}


def make_retriever(score=0.95):
    dense, sparse, reranker = MagicMock(), MagicMock(), MagicMock()
    dense.search.return_value = [HIT]
    sparse.search.return_value = [HIT]
    reranker.rerank.side_effect = lambda query, candidates, top_n: [
        {**c, "rerank_score": score} for c in candidates
    ]
    return HybridRetriever(dense, sparse, ReciprocalRankFusion(), reranker)


def ask(retriever):
    with patch.object(routes, "get_hybrid_retriever", return_value=retriever):
        res = client.post("/v1/ask/stream", json={"query": "What is the uptime?"})
    assert res.status_code == 200
    return [json.loads(line) for line in res.text.splitlines()]


def test_ask_streams_every_stage_in_order():
    events = ask(make_retriever())
    done = [e["stage"] for e in events if e.get("state") == "done"]
    assert done == [
        "dense_lookup", "bm25_lookup", "graph_lookup", "rrf_fusion", "rerank",
        "context_expansion", "generation", "verification",
    ]
    result = events[-1]
    assert result["type"] == "result"
    assert result["data"]["latency_ms"]["total_ms"] > 0


def test_citations_include_source_text():
    with patch.object(routes, "get_generator") as get_generator:
        from app.generation.generator import GroundedGenerator
        generator = GroundedGenerator()
        generator._client = None  # never call the real LLM from a test
        get_generator.return_value = generator
        data = ask(make_retriever())[-1]["data"]
    assert data["status"] == "SUCCESS"
    assert data["citations"][0]["text"] == HIT["parent_text"]


def test_ask_failure_names_the_stage_without_leaking_the_error():
    retriever = make_retriever()
    retriever.dense_retriever.search.side_effect = RuntimeError("secret-host refused")
    events = ask(retriever)
    assert events[-2]["stage"] == "dense_lookup" and events[-2]["state"] == "failed"
    assert events[-1] == {"type": "error"}
    assert "secret-host" not in json.dumps(events)


def test_upload_name_cannot_escape_temp_dir():
    seen = {}

    async def fake_ingest(path, tenant_id, timer):
        seen["path"] = path
        return IngestResponse(
            status="INDEXED", filename=path.name, content_hash="x", file_type="txt",
            tenant_id=tenant_id, version=1, total_chunks=1, message="",
        )

    with patch.object(routes, "_run_ingest", fake_ingest):
        res = client.post("/v1/ingest", files={"file": ("..\\..\\evil.txt", b"hi")})
    assert res.status_code == 201
    assert seen["path"].name == "evil.txt"
    assert seen["path"].parent.name.startswith("enterprise_rag_")


def test_oversized_upload_is_rejected():
    with patch.object(routes, "MAX_UPLOAD_MB", 0):
        res = client.post("/v1/ingest/stream", files={"file": ("a.txt", b"hi")})
    assert res.status_code == 413
