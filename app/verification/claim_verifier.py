"""
Claim-Level Citation Verification & Entailment Engine (Phase 4: Task 4.1 & 4.2)

Deconstructs generated answers into atomic factual claims, pairs each claim with
its cited context blocks, and audits whether the source text logically entails each claim.
"""

import os
import re
from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from app.generation.context import CitationBlock

class ClaimVerificationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNCITED = "UNCITED"

class VerifiedClaim(BaseModel):
    """An individual atomic claim audited against cited context blocks."""
    claim_text: str
    cited_indices: List[int] = Field(default_factory=list)
    status: ClaimVerificationStatus
    entailment_score: float = 0.0
    evidence_snippet: Optional[str] = None
    reasoning: str

class VerificationReport(BaseModel):
    """Aggregated citation and hallucination audit for an answer."""
    query: str
    raw_answer: str
    claims: List[VerifiedClaim] = Field(default_factory=list)
    total_claims: int = 0
    supported_claims: int = 0
    faithfulness_score: float = 0.0  # supported / total (0.0 to 1.0)
    is_fully_grounded: bool = False

class ClaimVerifier:
    """
    Audits generated answers for citation integrity and logical entailment.
    """

    def __init__(self, entailment_threshold: float = 0.50):
        self.entailment_threshold = entailment_threshold

    @staticmethod
    def extract_sentence_claims(text: str) -> List[Dict[str, Any]]:
        """
        Splits text into atomic sentences while tracking the specific citation
        brackets [1], [2] attached to each individual sentence.
        """
        # Split on sentence boundaries (period/question/exclamation followed by space or newline)
        raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        claims = []
        for i, raw_s in enumerate(raw_sentences):
            s = raw_s.strip()
            if not s or len(s) < 10:
                continue
            # "The limits are as follows:" only introduces the claims after it
            if s.rstrip("*_ ").endswith(":") and i + 1 < len(raw_sentences) and "[" not in s:
                continue
            # Find all citations within this specific sentence
            citations = [int(m) for m in re.findall(r"\[(\d+)\]", s)]
            # Clean citations out of the text to leave the raw factual assertion
            cleaned_text = re.sub(r"\[\d+\]", "", s).strip()
            # Normalize whitespace
            cleaned_text = re.sub(r"\s+", " ", cleaned_text)
            if len(cleaned_text) > 5:
                claims.append({
                    "claim_text": cleaned_text,
                    "cited_indices": sorted(list(set(citations))),
                })
        return claims

    def _compute_entailment_score(self, claim: str, source_text: str) -> float:
        """
        Computes token overlap and key-entity entailment between a claim and source text.
        Returns a normalized score between 0.0 and 1.0.
        """
        if not source_text or not claim:
            return 0.0
        claim_lower = claim.lower()
        source_lower = source_text.lower()
        # 1. Exact substring match
        if claim_lower in source_lower:
            return 1.0
        # 2. Token-level overlap on significant keywords
        stopwords = {
            "the", "is", "at", "which", "on", "and", "a", "an", "in", "to", "for",
            "of", "or", "by", "with", "from", "as", "based", "provided", "documentation",
        }
        claim_words = [w for w in re.findall(r"[a-zA-Z0-9_\-%₹$]+", claim_lower) if w not in stopwords and len(w) > 1]
        if not claim_words:
            return 1.0
        # Count matched words in source text
        matched_words = [w for w in claim_words if w in source_lower]
        word_overlap = len(matched_words) / len(claim_words)
        # 3. Numerical / Entity Check (crucial for enterprise RAG: numbers must match)
        claim_numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b|[₹$]\d+(?:,\d+)*", claim_lower)
        if claim_numbers:
            matched_numbers = [n for n in claim_numbers if n in source_lower]
            num_overlap = len(matched_numbers) / len(claim_numbers)
            # Numbers carry heavy weight in factual entailment
            combined_score = 0.6 * word_overlap + 0.4 * num_overlap
        else:
            combined_score = word_overlap
        return round(combined_score, 4)

    def verify_answer(
        self,
        query: str,
        answer: str,
        context_blocks: List[CitationBlock],
    ) -> VerificationReport:
        """
        Audits every claim in the answer against the provided citation blocks.
        Args:
            query: User's original question.
            answer: Generated LLM response with [1], [2] bracket citations.
            context_blocks: List of CitationBlock objects available during generation.
        Returns:
            VerificationReport detailing status for each claim and overall faithfulness.
        """
        block_map = {b.citation_id: b for b in context_blocks}
        sentence_claims = self.extract_sentence_claims(answer)
        verified_claims: List[VerifiedClaim] = []
        for item in sentence_claims:
            claim_text = item["claim_text"]
            citations = item["cited_indices"]
            # If the sentence has no citation bracket at all
            if not citations:
                verified_claims.append(
                    VerifiedClaim(
                        claim_text=claim_text,
                        cited_indices=[],
                        status=ClaimVerificationStatus.UNCITED,
                        entailment_score=0.0,
                        reasoning="Claim makes factual assertions without providing an inline citation.",
                    )
                )
                continue
            # Evaluate entailment against each cited block
            best_score = 0.0
            best_block = None
            for cite_idx in citations:
                block = block_map.get(cite_idx)
                if not block:
                    continue
                score = self._compute_entailment_score(claim_text, block.parent_text)
                if score > best_score:
                    best_score = score
                    best_block = block
            # A claim citing several blocks may join facts from each, so check them together too
            cited_blocks = [block_map[i] for i in citations if i in block_map]
            if best_block and len(cited_blocks) > 1:
                best_score = max(best_score, self._compute_entailment_score(
                    claim_text, "\n".join(b.parent_text for b in cited_blocks)
                ))
            # Determine verdict based on entailment threshold
            if best_score >= self.entailment_threshold:
                status = ClaimVerificationStatus.SUPPORTED
                reasoning = f"Verified by Block [{best_block.citation_id}] ({best_block.filename}) with {best_score:.1%} match."
                snippet = best_block.parent_text[:120].strip() + "..."
            else:
                status = ClaimVerificationStatus.UNSUPPORTED
                reasoning = (
                    f"Claim cited Block(s) {citations}, but source text does not sufficiently support "
                    f"the assertion (best entailment score: {best_score:.1%})."
                )
                snippet = best_block.parent_text[:120].strip() + "..." if best_block else None
            verified_claims.append(
                VerifiedClaim(
                    claim_text=claim_text,
                    cited_indices=citations,
                    status=status,
                    entailment_score=best_score,
                    evidence_snippet=snippet,
                    reasoning=reasoning,
                )
            )
        # Aggregate statistics
        total = len(verified_claims)
        supported = sum(1 for c in verified_claims if c.status == ClaimVerificationStatus.SUPPORTED)
        faithfulness = round(supported / total, 4) if total > 0 else 1.0
        is_fully_grounded = (supported == total) and (total > 0)
        return VerificationReport(
            query=query,
            raw_answer=answer,
            claims=verified_claims,
            total_claims=total,
            supported_claims=supported,
            faithfulness_score=faithfulness,
            is_fully_grounded=is_fully_grounded,
        )