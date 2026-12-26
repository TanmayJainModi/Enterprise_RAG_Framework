"""Removing documents from the keyword index and through the API. No models or databases needed."""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

os.environ["TESTING"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from app.api import routes
from app.ingestion.chunker import HierarchicalChunk
from app.main import app
from app.retrieval.bm25 import SparseRetriever

client = TestClient(app)


def chunk(filename, tenant, version=1):
    name = f"{tenant}_{filename}_v{version}"
    return HierarchicalChunk(
        chunk_id=name, parent_id=name, chunk_index=0, child_text=f"uptime promise {name}",
        parent_text=name, token_count=3,
        metadata={"filename": filename, "tenant_id": tenant, "version": version},
    )


def test_bm25_removes_all_versions_of_one_document_in_one_workspace(tmp_path):
    path = str(tmp_path / "bm25.pkl")
    index = SparseRetriever(persistence_path=path)
    index.index_chunks([chunk("a.txt", "t1"), chunk("a.txt", "t1", 2), chunk("b.txt", "t1"), chunk("a.txt", "t2")])
    assert index.remove_document("a.txt", "t1") == 2
    for current in (index, SparseRetriever(persistence_path=path)):  # in memory and reloaded
        assert [c.chunk_id for c in current.chunks] == ["t1_b.txt_v1", "t2_a.txt_v1"]
        assert len(current.corpus_tokens) == 2


def test_bm25_can_be_emptied_and_refilled(tmp_path):
    index = SparseRetriever(persistence_path=str(tmp_path / "bm25.pkl"))
    index.index_chunks([chunk("a.txt", "t1")])
    assert index.remove_document("a.txt", "t1") == 1
    assert index.search("uptime", tenant_id="t1") == []
    assert index.remove_document("a.txt", "t1") == 0
    assert index.index_chunks([chunk("a.txt", "t1")]) == 1


def remove(found=True, dense_error=None):
    session, retriever = AsyncMock(), MagicMock()
    session.scalar.return_value = "id" if found else None
    retriever.dense_retriever.remove_document.side_effect = dense_error
    factory = MagicMock()
    factory.return_value.__aenter__ = AsyncMock(return_value=session)
    factory.return_value.__aexit__ = AsyncMock(return_value=False)
    with patch.object(routes, "async_session_factory", factory), \
         patch.object(routes, "get_hybrid_retriever", return_value=retriever):
        res = client.delete("/v1/documents", params={"filename": "a & b.txt", "tenant_id": "t1"})
    return res, session, retriever


def test_remove_clears_both_indexes_and_the_record():
    res, session, retriever = remove()
    assert res.status_code == 204
    retriever.dense_retriever.remove_document.assert_called_once_with("a & b.txt", "t1")
    retriever.sparse_retriever.remove_document.assert_called_once_with("a & b.txt", "t1")
    session.commit.assert_awaited_once()


def test_removing_an_unknown_document_is_404_and_touches_nothing():
    res, session, retriever = remove(found=False)
    assert res.status_code == 404
    retriever.dense_retriever.remove_document.assert_not_called()
    session.commit.assert_not_awaited()


def test_failed_removal_keeps_the_record_so_it_can_be_retried():
    res, session, _ = remove(dense_error=RuntimeError("secret-host refused"))
    assert res.status_code == 503
    assert "secret-host" not in res.text
    session.commit.assert_not_awaited()
