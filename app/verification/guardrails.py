"""
Quality Guardrails & Calibrated Abstention Gate (Phase 4: Task 4.3)

Applies a dual-check gate to prevent delivery of unverified or hallucinated responses:
1. Retrieval Gate: Verifies top cross-encoder relevance >= threshold (default 0.60).
   Below it, an answer the LLM wrote is still considered, but every claim must be supported.
2. Verification Gate: Verifies that factual claims are SUPPORTED by cited blocks
"""


import os
from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from app.generation.context import ReconstructedContext, CitationBlock
from app.generation.generator import GroundedAnswer
from app.verification.claim_verifier import ClaimVerifier, VerificationReport, ClaimVerificationStatus

load_dotenv()

class RAGResponseStatus(str, Enum):
    SUCCESS = "SUCCESS"
    ABSTAIN = "ABSTAIN"
    FLAGGED = "FLAGGED"
class GuardedRAGResponse(BaseModel):
    """The enterprise-grade final response contract delivered to users or API callers."""
    status: RAGResponseStatus
    query: str
    answer: str
    confidence_score: float
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    suggested_documents: List[str] = Field(default_factory=list)
    abstention_reason: Optional[str] = None
    verification_report: Optional[VerificationReport] = None
    latency_ms: Optional[Dict[str, float]] = None

class QualityGuardrail:
    """
    Orchestrates safety checks, hallucination filtering, and calibrated abstention.
    """
    def __init__(
        self,
        retrieval_threshold: Optional[float] = None,
        faithfulness_threshold: float = 0.80,
    ):
        self.retrieval_threshold = (
            retrieval_threshold
            if retrieval_threshold is not None
            else float(os.getenv("RELEVANCE_THRESHOLD", 0.60))
        )
        self.faithfulness_threshold = faithfulness_threshold
        self.claim_verifier = ClaimVerifier()

    def evaluate(
        self,
        query: str,
        grounded_answer: GroundedAnswer,
        context: ReconstructedContext,
    ) -> GuardedRAGResponse:
        """
        Executes the dual-check safety gate:
        1. Checks for generator self-abstention or weak retrieval evidence
        2. Audits sentence-level claims for citation support
        """
        suggested_docs = list({b.filename for b in context.blocks if b.filename})
        # --- GATE 1: Check if generator already abstained or context is empty ---
        if grounded_answer.has_insufficient_context or not context.blocks:
            return GuardedRAGResponse(
                status=RAGResponseStatus.ABSTAIN,
                query=query,
                answer="I do not have sufficient verified evidence in indexed documents to answer this question.",
                confidence_score=0.0,
                citations=[],
                suggested_documents=suggested_docs,
                abstention_reason="Context did not contain relevant evidence for the query.",
            )
        
        # --- GATE 2: Retrieval Confidence Check ---
        top_retrieval_score = context.blocks[0].highest_score if context.blocks else 0.0
        low_relevance = top_retrieval_score < self.retrieval_threshold
        # The reranker can underrate a section that does hold the answer. The LLM has read the
        # sections and may decline, so its answer goes on to a stricter claim check. The offline
        # fallback cannot judge relevance, so for it a low score is final.
        if low_relevance and not grounded_answer.from_llm:
            return GuardedRAGResponse(
                status=RAGResponseStatus.ABSTAIN,
                query=query,
                answer=(
                    "I do not have sufficient verified evidence in indexed documents to answer this question. "
                    "The most relevant passages found did not meet our confidence threshold."
                ),
                confidence_score=round(top_retrieval_score, 4),
                citations=[],
                suggested_documents=suggested_docs,
                abstention_reason=f"Top retrieval score ({top_retrieval_score:.4f}) below threshold ({self.retrieval_threshold:.4f}).",
            )

        # --- GATE 3: Claim-Level Citation Verification Check ---
        report = self.claim_verifier.verify_answer(
            query=query,
            answer=grounded_answer.answer,
            context_blocks=context.blocks,
        )

        # Check for ungrounded claims (hallucinations)
        unsupported_claims = [c for c in report.claims if c.status == ClaimVerificationStatus.UNSUPPORTED]
        uncited_claims = [c for c in report.claims if c.status == ClaimVerificationStatus.UNCITED]

        # If faithfulness is below threshold or high-salience claims fail, abstain safely
        if (
            report.faithfulness_score < self.faithfulness_threshold
            or len(unsupported_claims) > 1
            or (low_relevance and not report.is_fully_grounded)
        ):
            return GuardedRAGResponse(
                status=RAGResponseStatus.ABSTAIN,
                query=query,
                answer="I cannot verify the accuracy of the answer against source documentation.",
                confidence_score=round(report.faithfulness_score, 4),
                citations=[],
                suggested_documents=suggested_docs,
                abstention_reason=f"Answer failed faithfulness audit ({report.faithfulness_score:.1%} supported).",
                verification_report=report,
            )

        # Format verified citations for the user
        formatted_citations = []
        for block in grounded_answer.context_blocks_used:
            formatted_citations.append({
                "citation_id": block.citation_id,
                "filename": block.filename,
                "section": block.section_title or "General",
                "page": block.page_number,
                "score": round(block.highest_score, 4),
                "text": block.parent_text,
            })

        # Calculate combined confidence: 50% retrieval confidence + 50% verification faithfulness
        combined_confidence = round(0.5 * top_retrieval_score + 0.5 * report.faithfulness_score, 4)

        # Determine status
        status = RAGResponseStatus.SUCCESS if report.is_fully_grounded else RAGResponseStatus.FLAGGED

        return GuardedRAGResponse(
            status=status,
            query=query,
            answer=grounded_answer.answer,
            confidence_score=combined_confidence,
            citations=formatted_citations,
            suggested_documents=suggested_docs,
            abstention_reason=None if status == RAGResponseStatus.SUCCESS else "Minor citation gaps detected.",
            verification_report=report,
        )