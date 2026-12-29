"""
Reciprocal Rank Fusion (RRF) Engine (Phase 2: Task 2.1)

Merges the ranked lists of the vector, keyword and (optional) graph searches by position, so their scores never need to be comparable.
"""

import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

class ReciprocalRankFusion:
    """
    Score(d) = sum over searches of weight / (k + rank of d in that search)

    k and the weights are balanced so that the best hits of every search reach the shortlist.
    With a large k and uneven weights, even the top hit of the lighter search scores below the
    last hit of the heavier one, and the lighter search can only reorder results, never add any.
    """

    def __init__(
        self,
        k: Optional[int] = None,
        dense_weight: Optional[float] = None,
        sparse_weight: Optional[float] = None,
        graph_weight: Optional[float] = None,
    ):
        def setting(value, name, default):
            return value if value is not None else float(os.getenv(name, default))

        self.k = k if k is not None else int(os.getenv("RRF_K", 10))
        self.dense_weight = setting(dense_weight, "RRF_DENSE_WEIGHT", 0.6)
        self.sparse_weight = setting(sparse_weight, "RRF_SPARSE_WEIGHT", 0.4)
        self.graph_weight = setting(graph_weight, "RRF_GRAPH_WEIGHT", 0.8)

    def fuse(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        top_k: int = 20,
        graph_results: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fuses ranked lists, each sorted best first, into one.

        Returns up to top_k hits sorted by rrf_score, each with its rank in every search
        (None where that search did not find it).
        """
        pool: Dict[str, Dict[str, Any]] = {}
        for name, weight, hits in (
            ("dense", self.dense_weight, dense_results),
            ("sparse", self.sparse_weight, sparse_results),
            ("graph", self.graph_weight, graph_results or []),
        ):
            for rank, hit in enumerate(hits, start=1):
                entry = pool.setdefault(hit["chunk_id"], {
                    "chunk_id": hit["chunk_id"],
                    "parent_id": hit.get("parent_id"),
                    "child_text": hit.get("child_text"),
                    "parent_text": hit.get("parent_text"),
                    "metadata": hit.get("metadata", {}),
                    "rrf_score": 0.0,
                    "dense_rank": None, "sparse_rank": None, "graph_rank": None,
                    "dense_score": None, "sparse_score": None,
                })
                entry["rrf_score"] += weight / (self.k + rank)
                entry[f"{name}_rank"] = rank
                if name == "graph":
                    entry["graph_path"] = hit.get("path", [])
                else:
                    entry[f"{name}_score"] = hit.get("score")

        return sorted(pool.values(), key=lambda x: x["rrf_score"], reverse=True)[:top_k]
