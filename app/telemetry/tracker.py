"""
Pipeline Latency Tracking & Telemetry Module (Task 5.4)

Tracks execution latency at microsecond precision across all stages of the
Enterprise RAG Pipeline:
1. Dense Vector Lookup (Qdrant)
2. Sparse Lexical Search (BM25)
3. Reciprocal Rank Fusion (RRF)
4. Cross-Encoder Re-ranking (bge-reranker-base)
5. Hierarchical Context Expansion & Deduplication
6. Grounded Generation (LLM)
7. Claim-Level Entailment & Guardrail Verification
"""

import time
from typing import Dict, Any, Callable, Optional
from contextlib import contextmanager
from pydantic import BaseModel, Field


class PipelineLatency(BaseModel):
    """Execution latency breakdown in milliseconds."""
    dense_lookup_ms: float = 0.0
    bm25_lookup_ms: float = 0.0
    graph_lookup_ms: float = 0.0
    rrf_fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    context_expansion_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "dense_lookup_ms": round(self.dense_lookup_ms, 2),
            "bm25_lookup_ms": round(self.bm25_lookup_ms, 2),
            "graph_lookup_ms": round(self.graph_lookup_ms, 2),
            "rrf_fusion_ms": round(self.rrf_fusion_ms, 2),
            "rerank_ms": round(self.rerank_ms, 2),
            "context_expansion_ms": round(self.context_expansion_ms, 2),
            "generation_ms": round(self.generation_ms, 2),
            "verification_ms": round(self.verification_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }


class StageTimer:
    """
    Context-managed performance profiler for pipeline stages.

    Usage:
        timer = StageTimer()
        with timer.stage("dense_lookup"):
            dense_results = dense_retriever.search(...)
        with timer.stage("bm25_lookup"):
            sparse_results = sparse_retriever.search(...)

        latencies = timer.get_summary()
    """

    def __init__(self, on_event: Optional[Callable[[Dict[str, Any]], None]] = None):
        """
        Args:
            on_event: Optional callback that receives an event as each stage starts,
                finishes or fails. The streaming endpoints use it to report live progress.
        """
        self._start_time = time.perf_counter()
        self.stage_times: Dict[str, float] = {}
        self._on_event = on_event

    def emit(self, event: Dict[str, Any]) -> None:
        if self._on_event:
            self._on_event(event)

    @contextmanager
    def stage(self, stage_name: str):
        """Times a stage. Yields a dict the caller can fill with details about the outcome."""
        detail: Dict[str, Any] = {}
        self.emit({"type": "stage", "stage": stage_name, "state": "running"})
        t0 = time.perf_counter()
        state = "failed"
        try:
            yield detail
            state = "done"
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.stage_times[f"{stage_name}_ms"] = elapsed_ms
            self.emit({
                "type": "stage",
                "stage": stage_name,
                "state": state,
                "ms": round(elapsed_ms, 2),
                "detail": detail,
            })

    def get_summary(self) -> PipelineLatency:
        total_ms = (time.perf_counter() - self._start_time) * 1000.0
        return PipelineLatency(
            dense_lookup_ms=self.stage_times.get("dense_lookup_ms", 0.0),
            bm25_lookup_ms=self.stage_times.get("bm25_lookup_ms", 0.0),
            graph_lookup_ms=self.stage_times.get("graph_lookup_ms", 0.0),
            rrf_fusion_ms=self.stage_times.get("rrf_fusion_ms", 0.0),
            rerank_ms=self.stage_times.get("rerank_ms", 0.0),
            context_expansion_ms=self.stage_times.get("context_expansion_ms", 0.0),
            generation_ms=self.stage_times.get("generation_ms", 0.0),
            verification_ms=self.stage_times.get("verification_ms", 0.0),
            total_ms=total_ms,
        )
