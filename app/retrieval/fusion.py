"""
Reciprocal Rank Fusion (RRF) Engine (Phase 2: Task 2.1)

Merges heterogeneous ranking scores from Dense (Cosine Similarity) and Sparse (BM25) retrieval channels into a unified, normalized rankin using rank-reciprocal weighting.
"""

import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

class ReciprocalRankFusion:
    """
    Implements Reciprocal Rank Fusion (RRF) according to the formula:
        RRF_Score(d) = w_dense * (a / (k + rank_dense(d))) + w_sparse * (1 / (k + rank_sparse(d)))
    """

    def __init__(
        self,
        k : Optional[int] = None,
        dense_weight: Optional[float] = None,
        sparse_weight: Optional[float] = None,
    ):
        self.k = k if k is not None else int(os.getenv("RRF_K", 60))
        self.dense_weight = (
            dense_weight
            if dense_weight is not None
            else float(os.getenv("RRF_DENSE_WEIGHT", 0.7))
        )
        self.sparse_weight = (
            sparse_weight
            if sparse_weight is not None
            else float(os.getenv("RRF_SPARSE_WEIGHT", 0.3))
        )

    def fuse(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Fuses dense and sparse candidate lists into a single ranked list.

        Args:
            dense_results: List of chunk hits from DenseRetriever sorted descending by score.
            sparse_results: List of chunk hits from SparseRetriever sorted descending by score.
            top_k: Number of fused candidates to return.

        Returns:
            List of fused chunk hits sorted descending by rrf_score.
        """
        # Map : chunk_id -> {"chunk_data": dict, "rrf_score": float, "dense_rank": int, "sparse_rank": int}
        fused_pool: Dict[str, Dict[str, Any]] = {}

        # 1. Process Dense Results
        for rank, hit in enumerate(dense_results, start=1):
            chunk_id = hit["chunk_id"]
            dense_contribution = self.dense_weight * (1.0 / (self.k + rank))

            if chunk_id not in fused_pool:
                fused_pool[chunk_id] = {
                    "chunk_id": chunk_id,
                    "parent_id": hit.get("parent_id"),
                    "child_text": hit.get("child_text"),
                    "parent_text":  hit.get("parent_text"),
                    "metadata":  hit.get("metadata", {}),
                    "rrf_score": dense_contribution,
                    "dense_rank": rank,
                    "sparse_rank": None,
                    "dense_score": hit.get("score"),
                    "sparse_score": None,
                }
            else:
                fused_pool[chunk_id]["rrf_score"] += dense_contribution
                fused_pool[chunk_id]["dense_rank"] = rank
                fused_pool[chunk_id]["dense_score"] = hit.get("score")


        # 2. Process Sparse (BM25) Results
        for rank, hit in enumerate(sparse_results, start=1):
            chunk_id = hit["chunk_id"]
            sparse_contribution = self.sparse_weight * (1.0 / (self.k + rank))

            if chunk_id not in fused_pool:
                fused_pool[chunk_id] = {
                    "chunk_id": chunk_id,
                    "parent_id": hit.get("parent_id"),
                    "child_text": hit.get("child_text"),
                    "parent_text": hit.get("parent_text"),
                    "metadata": hit.get("metadata", {}),
                    "rrf_score": sparse_contribution,
                    "dense_rank": None,
                    "sparse_rank": rank,
                    "dense_score": None,
                    "sparse_score": hit.get("score"),
                }
            else:
                fused_pool[chunk_id]["rrf_score"] += sparse_contribution
                fused_pool[chunk_id]["sparse_rank"] = rank
                fused_pool[chunk_id]["sparse_score"] = hit.get("score")


        # 3. Sort descending by fused RRF score
        fused_candidates = list(fused_pool.values())
        fused_candidates.sort(key=lambda x: x["rrf_score"], reverse=True)


        return fused_candidates[:top_k]