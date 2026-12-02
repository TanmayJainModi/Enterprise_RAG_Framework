"""
Cross-Encoder Reranking Engine (Phase 2: Task 2.2)

Performs deep cross-attention reranking over the fused candidate pool using
BAAI/bge-reranker-base to maximize precision before feeding contexts to the LLM.
"""

import os
import math
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Ensure model cache stays strictly on D: drive and use offline cache immediately
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\huggingface")
os.environ.setdefault("TORCH_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\torch")

load_dotenv()

from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    """
    Reranks Top-K candiadtes using full cross-attention between query an passage.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or os.getenv(
            "CROSS_ENCODER_RERANKER_MODEL", "BAAI/bge-reranker-base"
        )
        self.device = device # Auto detected by sentence transformers if None

        print(f"[CrossEncoderReranker] Loading model: {self.model_name}...")
        self.model = CrossEncoder(self.model_name, device = self.device)


    @staticmethod
    def _sigmoid(logit: float) -> float:
        """Converts raw transformer logits to a normalized [0, 1] probability score."""
        return 1.0 / (1.0 + math.exp(-logit))

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_n: int = 5,
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """
        Reranks a list of candidate chunks against the query.

        Args:
            query: User's question or search query.
            candiates: List of fuse chunk dictionaries from ReciprocalRankFusion.
            top_n: Number of highest-relevance chunks to return.
            batch_size: CrossEncoder inference batch size.

        Returns:
            Top-N candidates sorted descending by rerank_score (normalized 0.0 - 1.0).
        """

        if not candidates:
            return []

        # Build (query, passage) pairs for joint cross-attention
        pairs = [(query, c["child_text"]) for c in candidates]

        # Computer raw logits from the cross-encoder
        raw_scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

        # Attach normalized rerank score to each candidate
        reranked_pool = []
        for candidate, raw_score in zip(candidates, raw_scores):
            # Normalize logits to [0,1] probability
            normalized_score = self._sigmoid(float(raw_score))

            enriched_candidate = dict(candidate)
            enriched_candidate["rerank_score"] = round(normalized_score, 4)
            enriched_candidate["raw_logit"] = round(float(raw_score), 4)
            reranked_pool.append(enriched_candidate)

        # Sor descending by rerank_score
        reranked_pool.sort(key=lambda x: x["rerank_score"], reverse = True)

        return reranked_pool[:top_n]