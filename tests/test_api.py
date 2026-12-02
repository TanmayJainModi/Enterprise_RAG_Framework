"""
FastAPI REST API Verification Suite (Task 4.4 & Phase 5)

Tests all REST endpoints directly:
1. GET / - Service info and root health (root)
2. GET /v1/health - PostgreSQL & Qdrant connectivity probe (health_check)
3. POST /v1/ask - End-to-end query answering, guardrails & latency telemetry (ask_question)
4. POST /v1/ask - Calibrated abstention on low-relevance candidates
5. POST /v1/ingest - Multi-format upload, extension validation & rejection (ingest_document)
"""

import sys
import os
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch
from fastapi import HTTPException, UploadFile

os.environ["TESTING"] = "1"

# Force UTF-8 on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import root
from app.api.routes import health_check, ask_question, ingest_document, validate_document_file
from app.api.schemas import AskRequest, HealthResponse
from app.verification.guardrails import GuardedRAGResponse, RAGResponseStatus
from app.api import routes


def test_root_endpoint():
    print("\n" + "=" * 80)
    print("[Test 1/5] Testing GET / Root Service Info")
    print("=" * 80)

    data = root()
    print("Response Dict:", data)

    assert data["service"] == "Enterprise Hybrid RAG Platform"
    assert data["version"] == "1.0.0"
    assert data["status"] == "OPERATIONAL"
    assert "endpoints" in data
    print("  [OK] GET / returned operational status and API registry!")


def test_health_check_endpoint():
    print("\n" + "=" * 80)
    print("[Test 2/5] Testing GET /v1/health Readiness & Liveness Probe")
    print("=" * 80)

    data = health_check()
    print("Health Probe Response:", data)

    assert isinstance(data, HealthResponse)
    assert data.status in ["HEALTHY", "DEGRADED"]
    assert isinstance(data.postgres_connected, bool)
    assert isinstance(data.qdrant_connected, bool)
    assert data.service_version == "1.0.0"
    print("  [OK] GET /v1/health successfully executed health probe!")


def test_ask_endpoint_with_telemetry():
    print("\n" + "=" * 80)
    print("[Test 3/5] Testing POST /v1/ask Grounded Query & Telemetry Latency")
    print("=" * 80)

    # Mock hybrid retriever to return high-scoring chunk
    mock_retrieved_chunks = [
        {
            "id": "c_sla_1",
            "chunk_id": "c_sla_1",
            "parent_id": "sec_uptime",
            "document_id": "doc_sla",
            "child_text": "The Enterprise Intelligence Platform guarantees an aggregate monthly service uptime of 99.95%.",
            "parent_text": "Enterprise Service Level Agreement & Refund Policy. 1. System Uptime Commitment: The Enterprise Intelligence Platform guarantees an aggregate monthly service uptime of 99.95%.",
            "filename": "company_sla_policy.txt",
            "section_title": "System Uptime Commitment",
            "page_number": 1,
            "rerank_score": 0.92,
        }
    ]

    with patch.object(routes, "get_hybrid_retriever") as mock_get_retriever:
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = mock_retrieved_chunks
        mock_get_retriever.return_value = mock_retriever

        request = AskRequest(
            query="What is the monthly uptime commitment?",
            tenant_id="enterprise_corp",
            top_k=3,
        )

        response: GuardedRAGResponse = ask_question(request)

        print(f"Status:           {response.status}")
        print(f"Query:            {response.query}")
        print(f"Answer:           {response.answer}")
        print(f"Confidence Score: {response.confidence_score}")
        print(f"Citations:        {response.citations}")
        print(f"Telemetry Latency Profile (ms): {response.latency_ms}")

        assert response.status in [RAGResponseStatus.SUCCESS, RAGResponseStatus.ABSTAIN]
        assert response.latency_ms is not None
        assert "dense_lookup_ms" in response.latency_ms
        assert "rerank_ms" in response.latency_ms
        assert "total_ms" in response.latency_ms
        assert response.latency_ms["total_ms"] >= 0.0

        print("  [OK] POST /v1/ask successfully verified response contract and stage latency profiling!")


def test_ask_endpoint_low_score_abstention():
    print("\n" + "=" * 80)
    print("[Test 4/5] Testing POST /v1/ask Calibrated Abstention on Low-Relevance Candidates")
    print("=" * 80)

    # Mock hybrid retriever returning below-threshold candidates (< 0.60)
    mock_weak_chunks = [
        {
            "id": "c_irrelevant",
            "chunk_id": "c_irrelevant",
            "parent_id": "sec_other",
            "document_id": "doc_other",
            "child_text": "Random unrelated text about company picnic events.",
            "parent_text": "Random unrelated text about company picnic events in the summer.",
            "filename": "picnic.txt",
            "section_title": "Social Events",
            "page_number": 1,
            "rerank_score": 0.35,  # Well below 0.60 threshold
        }
    ]

    with patch.object(routes, "get_hybrid_retriever") as mock_get_retriever:
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = mock_weak_chunks
        mock_get_retriever.return_value = mock_retriever

        request = AskRequest(
            query="What are the specs of the quantum reactor?",
            tenant_id="enterprise_corp",
            top_k=3,
        )

        response: GuardedRAGResponse = ask_question(request)

        print(f"Status:           {response.status}")
        print(f"Answer:           {response.answer}")
        print(f"Confidence Score: {response.confidence_score}")
        print(f"Abstention:       {response.abstention_reason}")

        assert response.status == RAGResponseStatus.ABSTAIN
        assert "confidence" in response.answer.lower() or "sufficient" in response.answer.lower()
        print("  [OK] Gate 1 successfully rejected weak candidates and returned structured abstention!")


def test_ingest_endpoint_unsupported_file():
    print("\n" + "=" * 80)
    print("[Test 5/5] Testing POST /v1/ingest File Type Validation")
    print("=" * 80)

    try:
        validate_document_file("malicious_binary.exe")
        assert False, "Should have raised HTTPException 400"
    except HTTPException as exc:
        print(f"Caught expected HTTPException: {exc.status_code} - {exc.detail}")
        assert exc.status_code == 400
        assert "Unsupported file format" in exc.detail
        print("  [OK] Rejected unsupported file format with 400 Bad Request!")

    # Verify supported extensions pass
    assert validate_document_file("policy.pdf") == ".pdf"
    assert validate_document_file("notes.md") == ".md"
    assert validate_document_file("readme.txt") == ".txt"
    print("  [OK] Validated that .pdf, .md, and .txt files are accepted!")


def run_all_api_tests():
    print("=" * 80)
    print("STARTING FASTAPI REST API VERIFICATION SUITE")
    print("=" * 80)

    test_root_endpoint()
    test_health_check_endpoint()
    test_ask_endpoint_with_telemetry()
    test_ask_endpoint_low_score_abstention()
    test_ingest_endpoint_unsupported_file()

    print("\n" + "=" * 80)
    print("ALL FASTAPI REST API TESTS PASSED SUCCESSFULLY! [OK]")
    print("=" * 80)


if __name__ == "__main__":
    run_all_api_tests()
