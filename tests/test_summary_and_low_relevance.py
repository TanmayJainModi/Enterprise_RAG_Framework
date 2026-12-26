"""Document summaries, and answers when the reranker is unsure. No models or databases needed."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

os.environ["TESTING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.generation.context import ContextReconstructor
from app.generation.generator import GroundedGenerator
from app.ingestion.parser import DocumentParser
from app.ingestion.summarizer import DocumentSummarizer
from app.retrieval.bm25 import SparseRetriever
from app.verification.guardrails import QualityGuardrail, RAGResponseStatus

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample_docs" / "company_sla_policy.txt"
SECTION = "Tenant data is encrypted at rest using AES-256 and in transit via TLS 1.3."


def fake_llm(reply):
    client = MagicMock()
    if isinstance(reply, Exception):
        client.chat.completions.create.side_effect = reply
    else:
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )
    return client


def answer(client, score=0.51):
    context = ContextReconstructor().reconstruct([
        {"chunk_id": "c", "parent_id": "p", "child_text": SECTION, "parent_text": SECTION, "rerank_score": score}
    ])
    generator = GroundedGenerator(relevance_threshold=0.6)
    generator._client = client
    result = generator.generate("How is network traffic protected?", context)
    return QualityGuardrail(retrieval_threshold=0.6).evaluate("q", result, context)


def test_low_relevance_llm_answer_is_kept_when_fully_supported():
    assert answer(fake_llm("Data in transit is encrypted via TLS 1.3 [1].")).status == RAGResponseStatus.SUCCESS


def test_low_relevance_llm_answer_is_refused_when_any_claim_is_uncited():
    reply = "Data is encrypted via TLS 1.3 [1]. " * 5 + "Keys rotate every ninety days."
    # Five of six claims pass the usual 80% bar, but not the stricter low-relevance one
    assert answer(fake_llm(reply), score=0.51).status == RAGResponseStatus.ABSTAIN
    assert answer(fake_llm(reply), score=0.70).status == RAGResponseStatus.FLAGGED


def test_llm_can_decline():
    reply = "I do not have sufficient information in the provided context to answer this question."
    assert answer(fake_llm(reply)).status == RAGResponseStatus.ABSTAIN


def test_low_relevance_is_refused_without_llm_or_when_it_fails():
    assert answer(None).status == RAGResponseStatus.ABSTAIN
    assert answer(fake_llm(RuntimeError("down"))).status == RAGResponseStatus.ABSTAIN


def summarizer(client):
    s = DocumentSummarizer(client=client or MagicMock())
    s._client = client
    return s


def test_outline_summary_uses_title_and_headings():
    doc = DocumentParser().parse_file(SAMPLE, tenant_id="t")
    chunk = summarizer(None).summarize(doc)
    assert chunk.parent_text == (
        "This document is about Enterprise Service Level Agreement & Refund Policy, and covers: "
        "System Uptime Commitment; Incident Severity and Response Times; "
        "Service Credits and Refund Eligibility; Data Retention and Security Compliance."
    )
    assert chunk.metadata["summary"] == "outline"


def test_llm_summary_and_fallback():
    doc = DocumentParser().parse_file(SAMPLE, tenant_id="t")
    chunk = summarizer(fake_llm("This document is an SLA.")).summarize(doc)
    assert (chunk.parent_text, chunk.metadata["summary"]) == ("This document is an SLA.", "llm")
    assert summarizer(fake_llm(RuntimeError("down"))).summarize(doc).metadata["summary"] == "outline"


def test_bm25_replaces_a_rewritten_summary(tmp_path):
    doc = DocumentParser().parse_file(SAMPLE, tenant_id="t")
    old = summarizer(None).summarize(doc)
    index = SparseRetriever(persistence_path=str(tmp_path / "bm25.pkl"))
    assert index.index_chunks([old]) == 1
    assert index.index_chunks([old]) == 0
    assert index.index_chunks([old.model_copy(update={"parent_text": "new"})]) == 1
    assert [c.parent_text for c in index.chunks] == ["new"]
