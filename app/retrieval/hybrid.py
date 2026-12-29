"""
Two-Stage Hybrid Retrieval Orchestrator (Phase 2: Task 2.3 & 2.4)

Coordinates:
Stage 1: Recall (Dense k-NN via Qdrant + Sparse Lexical via BM25 + optional graph search)
Fusion: Reciprocal Rank Fusion (RRF) -> Top-20 Candidates
Stage 2: High-Precision Cross-Attention Reranking -> Top-5 Contexts
"""
import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from app.retrieval.dense import DenseRetriever
from app.retrieval.bm25 import SparseRetriever
from app.retrieval.graph import GraphRetriever
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.reranker import CrossEncoderReranker
from app.telemetry.tracker import StageTimer

load_dotenv()


def _summarize_hits(hits: List[Dict[str, Any]], *score_keys: str, limit: int = 5) -> Dict[str, Any]:
    """Compact view of a ranked list, reported as stage detail."""
    return {
        "count": len(hits),
        "hits": [
            {
                "chunk_id": h.get("chunk_id"),
                "section": (h.get("metadata") or {}).get("section_title"),
                "filename": (h.get("metadata") or {}).get("filename"),
                "text": (h.get("child_text") or "")[:160],
                **{k: h.get(k) for k in score_keys},
            }
            for h in hits[:limit]
        ],
    }


def graph_search_enabled() -> bool:
    return os.getenv("GRAPH_SEARCH", "1") == "1"


class HybridRetriever:
    """
    Unified entry point for enterprise hybrid retrieval with cross-encoder reranking.
    """

    def __init__(
        self,
        dense_retriever: Optional[DenseRetriever] = None,
        sparse_retriever: Optional[SparseRetriever] = None,
        fusion_engine: Optional[ReciprocalRankFusion] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        candidates_fused: Optional[int] = None,
        final_reranked: Optional[int] = None,
        graph_search: Optional[bool] = None,
    ):
        self.dense_retriever = dense_retriever or DenseRetriever()
        self.sparse_retriever = sparse_retriever or SparseRetriever()
        if graph_search is None:
            graph_search = graph_search_enabled()
        self.graph_retriever = GraphRetriever(self.sparse_retriever) if graph_search else None
        self.fusion_engine = fusion_engine or ReciprocalRankFusion()
        self.reranker = reranker or CrossEncoderReranker()
        self.candidates_fused = candidates_fused or int(
            os.getenv("TOP_CANDIDATES_FUSED", 20)
        )
        self.final_reranked = final_reranked or int(
            os.getenv("TOP_FINAL_RERANKED", 5)
        )


    def retrieve(
        self,
        query: str,
        tenant_id: str = "default",
        top_k: Optional[int] = None,
        timer: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes end-to-end two-stage hybrid retrieval:
        1. Dense Vector Search (Cosine Similarity)
        2. Sparse Lexical Search (BM25)
        3. Graph Search over shared names (unless GRAPH_SEARCH=0)
        4. Reciprocal Rank Fusion (RRF)
        5. Cross-Encoder Precision Reranking

        Args:
            query: User's question or search query.
            tenant_id: Multi-tenant isolation identifier.
            top_k: Final number of high-precision chunks to return (default: 5).
            timer: Optional StageTimer for latency tracking.

        Returns:
            List of final Top-K chunks sorted by rerank_score.
        """
        target_k = top_k or self.final_reranked
        limit = self.candidates_fused
        timer = timer or StageTimer()

        # 1. Recall: each search returns its own ranked list
        with timer.stage("dense_lookup") as detail:
            dense = self.dense_retriever.search(query=query, top_k=limit, tenant_id=tenant_id)
            detail.update(_summarize_hits(dense, "score"))
        with timer.stage("bm25_lookup") as detail:
            sparse = self.sparse_retriever.search(query=query, top_k=limit, tenant_id=tenant_id)
            detail.update(_summarize_hits(sparse, "score"))
        graph = []
        if self.graph_retriever:
            with timer.stage("graph_lookup") as detail:
                graph = self.graph_retriever.search(
                    query=query, top_k=limit, tenant_id=tenant_id, seed_lists=(dense, sparse)
                )
                detail.update(_summarize_hits(graph, "score", "path"))
                found = {h["chunk_id"] for h in dense + sparse}
                detail["new"] = sum(h["chunk_id"] not in found for h in graph)

        # 2. Fusion by rank
        with timer.stage("rrf_fusion") as detail:
            fused = self.fusion_engine.fuse(dense, sparse, top_k=limit, graph_results=graph)
            detail.update(_summarize_hits(fused, "rrf_score", "dense_rank", "sparse_rank", "graph_rank"))
        if not fused:
            return []

        # 3. Precision: the cross-encoder reorders the shortlist
        with timer.stage("rerank") as detail:
            final = self.reranker.rerank(query=query, candidates=fused, top_n=target_k)
            detail.update(_summarize_hits(final, "rerank_score"))
        return final
