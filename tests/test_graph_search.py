"""Graph search over linked names, and fusing it with the other searches. No models or databases needed."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.chunker import HierarchicalChunk
from app.retrieval.graph import GraphRetriever, names_in

FACTS = [
    "Priya Nair manages the Payments Team. Payment is due monthly.",
    "The Payments Team owns the Checkout Service.",
    "Customers of the Checkout Service are on the Gold Plan.",
    "Gold Plan customers receive a 25% credit for outages.",
    "The office closes at 6pm.",
]


def chunk(text, name, tenant="t"):
    return HierarchicalChunk(
        chunk_id=name, parent_id=name, chunk_index=0, child_text=text, parent_text=text,
        token_count=len(text.split()), metadata={"tenant_id": tenant, "filename": f"{name}.txt"},
    )


def source(tenant="t"):
    return SimpleNamespace(chunks=[chunk(t, str(i), tenant) for i, t in enumerate(FACTS)])


def test_names_are_told_apart_from_ordinary_words():
    assert names_in(FACTS[0]) == {"priya nair", "payments team"}
    assert names_in("ISO-27001 and TLS apply. However, the rules differ.") == {"iso-27001", "tls"}
    assert names_in("On Monday the team met.") == frozenset()
    assert names_in("On 4 May the Checkout Service failed.") == {"checkout service"}


def test_reaches_a_passage_that_shares_no_words_with_the_question():
    hits = GraphRetriever(source()).search("who covers the checkout service?", tenant_id="t")
    by_id = {h["chunk_id"]: h for h in hits}
    assert {"1", "2"} == {h["chunk_id"] for h in hits[:2]}           # name it directly
    assert by_id["3"]["path"] == ["checkout service", "gold plan"]   # one step further
    assert "4" not in by_id


def test_starts_from_other_searches_when_the_question_has_no_names():
    graph = GraphRetriever(source())
    assert graph.search("what is the refund?", tenant_id="t") == []
    seeds = [{"chunk_id": "3"}, {"chunk_id": "gone"}]
    assert "2" in {h["chunk_id"] for h in graph.search("what is the refund?", tenant_id="t", seed_lists=(seeds,))}


def test_workspaces_stay_apart_and_changes_show_at_once():
    index = source()
    graph = GraphRetriever(index)
    assert graph.search("checkout service", tenant_id="other") == []
    index.chunks = [c for c in index.chunks if c.chunk_id != "1"]
    assert "1" not in {h["chunk_id"] for h in graph.search("checkout service", tenant_id="t")}
    index.chunks = []
    assert graph.search("checkout service", tenant_id="t") == []
