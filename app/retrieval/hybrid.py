"""
Two-Stage Hybrid Retrieval Orchestrator (Phase 2: Task 2.3 & 2.4)

Coordinates:
Stage 1: Fast Parallel Recall (Dense k-NN via Qdrant + Sparse Lexical via BM25)
Fusion: Reciprocal Rank Fusion (RRF) -> Top-20 Candidates
Stage 2: High-Precision Cross-Attention Reranking -> Top-5 Contexts
"""
import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from app.retrieval.dense import DenseRetriever
from app.retrieval.bm25 import SparseRetriever
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.reranker import CrossEncoderReranker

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
    ):
        self.dense_retriever = dense_retriever or DenseRetriever()
        self.sparse_retriever = sparse_retriever or SparseRetriever()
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
        3. Reciprocal Rank Fusion (RRF)
        4. Cross-Encoder Precision Reranking

        Args:
            query: User's question or search query.
            tenant_id: Multi-tenant isolation identifier.
            top_k: Final number of high-precision chunks to return (default: 5).
            timer: Optional StageTimer for latency tracking.

        Returns:
            List of final Top-K chunks sorted by rerank_score.
        """
        target_k = top_k or self.final_reranked

        # 1. Stage 1: Fast Parallel Recall
        if timer:
            with timer.stage("dense_lookup") as detail:
                dense_candidates = self.dense_retriever.search(
                    query=query,
                    top_k=self.candidates_fused,
                    tenant_id=tenant_id,
                )
                detail.update(_summarize_hits(dense_candidates, "score"))
            with timer.stage("bm25_lookup") as detail:
                sparse_candidates = self.sparse_retriever.search(
                    query=query,
                    top_k=self.candidates_fused,
                    tenant_id=tenant_id,
                )
                detail.update(_summarize_hits(sparse_candidates, "score"))
            with timer.stage("rrf_fusion") as detail:
                fused_candidates = self.fusion_engine.fuse(
                    dense_results=dense_candidates,
                    sparse_results=sparse_candidates,
                    top_k=self.candidates_fused,
                )
                detail.update(_summarize_hits(fused_candidates, "rrf_score", "dense_rank", "sparse_rank"))
            if not fused_candidates:
                return []
            with timer.stage("rerank") as detail:
                final_results = self.reranker.rerank(
                    query=query,
                    candidates=fused_candidates,
                    top_n=target_k,
                )
                detail.update(_summarize_hits(final_results, "rerank_score"))
            return final_results

        dense_candidates = self.dense_retriever.search(
            query=query,
            top_k=self.candidates_fused,
            tenant_id=tenant_id,
        )

        sparse_candidates = self.sparse_retriever.search(
            query=query,
            top_k=self.candidates_fused,
            tenant_id=tenant_id,
        )

        # 2. Stage 1.5: Reciprocal Rank Fusion (RRF)
        fused_candidates = self.fusion_engine.fuse(
            dense_results=dense_candidates,
            sparse_results=sparse_candidates,
            top_k=self.candidates_fused,
        )

        if not fused_candidates:
            return []

        # 3. Stage 2: Cross-Engine High-Precision Reranking
        final_results = self.reranker.rerank(
            query=query,
            candidates=fused_candidates,
            top_n=target_k,
        )

        return final_results