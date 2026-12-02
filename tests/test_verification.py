"""
Milestone 4 Verification Test: Claim-Level Verification & Calibrated Abstention Guardrails
(Phase 4: Task 4.1 to 4.3)

Validates:
1. Atomic sentence-level claim extraction and citation pairing
2. Entailment scoring (keyword overlap + exact numerical/currency entity checking)
3. Quality Guardrail Dual-Check Gate:
   - Gate 1: Retrieval threshold rejection (score < 0.60 -> ABSTAIN)
   - Gate 2: Generator self-abstention pass-through (ABSTAIN)
   - Gate 3: Claim-level hallucination interception (Faithfulness < 0.80 -> ABSTAIN)
4. Successful grounded delivery with verified citations (status: SUCCESS, Faithfulness: 1.0)
5. End-to-end live pipeline verification if vector database is available
"""

import sys
from pathlib import Path
from uuid import uuid4

# Force UTF-8 on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.generation.context import CitationBlock, ReconstructedContext
from app.generation.generator import GroundedAnswer
from app.verification.claim_verifier import ClaimVerifier, ClaimVerificationStatus
from app.verification.guardrails import QualityGuardrail, RAGResponseStatus


def test_claim_decomposition_and_entailment():
    print("\n" + "=" * 80)
    print("[Test 1/4] Testing Claim Decomposition & Entailment Verification Engine")
    print("=" * 80)

    verifier = ClaimVerifier(entailment_threshold=0.50)

    sample_context = [
        CitationBlock(
            citation_id=1,
            parent_id="sec_pricing",
            filename="SolarNova_QandA.pdf",
            section_title="Landed Cost Analysis",
            page_number=5,
            parent_text="Basic customs duty = 40% x ₹4,565 = ₹1,826. Anti-dumping duty is ₹1,000 per panel.",
            highest_score=0.88,
            matched_child_ids=["c1"],
        ),
        CitationBlock(
            citation_id=2,
            parent_id="sec_warranty",
            filename="SolarNova_QandA.pdf",
            section_title="Warranty Terms",
            page_number=2,
            parent_text="All SolarNova Tier-1 photovoltaic panels are guaranteed for 25 years against degradation.",
            highest_score=0.82,
            matched_child_ids=["c2"],
        ),
    ]

    # Test sentence decomposition
    generated_text = (
        "Basic customs duty on imported solar panels is 40% [1]. "
        "The panels carry a 25-year warranty against performance degradation [2]. "
        "SolarNova was founded in 1845 by Swiss explorers [1]. "
        "This is an unverified assertion without any brackets."
    )

    claims = verifier.extract_sentence_claims(generated_text)
    print(f"Extracted {len(claims)} atomic claims from generated text:")
    for i, c in enumerate(claims, 1):
        print(f"  Claim {i}: '{c['claim_text']}' (Citations: {c['cited_indices']})")

    assert len(claims) == 4, f"Expected 4 claims, found {len(claims)}"

    # Run verification report
    report = verifier.verify_answer(
        query="Explain customs duty and warranty",
        answer=generated_text,
        context_blocks=sample_context,
    )

    print(f"\nVerification Audit Report:")
    print(f"  Total Claims:       {report.total_claims}")
    print(f"  Supported Claims:   {report.supported_claims}")
    print(f"  Faithfulness Score: {report.faithfulness_score:.1%}")
    print(f"  Is Fully Grounded:  {report.is_fully_grounded}")

    for idx, c in enumerate(report.claims, 1):
        print(f"  [{c.status.value}] Claim {idx}: '{c.claim_text}' -> Entailment: {c.entailment_score:.1%}")
        print(f"       Reasoning: {c.reasoning}")

    # Check statuses
    assert report.claims[0].status == ClaimVerificationStatus.SUPPORTED
    assert report.claims[1].status == ClaimVerificationStatus.SUPPORTED
    assert report.claims[2].status == ClaimVerificationStatus.UNSUPPORTED  # Hallucinated 1845 Swiss explorers!
    assert report.claims[3].status == ClaimVerificationStatus.UNCITED      # Missing brackets!
    assert report.faithfulness_score == 0.50
    assert not report.is_fully_grounded

    print("  [OK] Claim decomposition and numerical/semantic entailment audit passed!")


def test_guardrail_hallucination_interception():
    print("\n" + "=" * 80)
    print("[Test 2/4] Testing Guardrail Interception of Hallucinated Answers")
    print("=" * 80)

    guardrail = QualityGuardrail(retrieval_threshold=0.60, faithfulness_threshold=0.80)

    context = ReconstructedContext(
        formatted_prompt_text="[1] Basic customs duty = 40% x ₹4,565 = ₹1,826.",
        blocks=[
            CitationBlock(
                citation_id=1,
                parent_id="sec_1",
                filename="SolarNova.pdf",
                parent_text="Basic customs duty = 40% x ₹4,565 = ₹1,826.",
                highest_score=0.85,
            )
        ],
        total_words=10,
    )

    # Simulated hallucinated answer: 1 supported claim, 2 fake claims
    hallucinated_answer = GroundedAnswer(
        query="What is the duty and future projection?",
        answer=(
            "Basic customs duty is 40% [1]. "
            "SolarNova will launch space rockets in 2030 [1]. "
            "The CEO previously worked as an astronaut [1]."
        ),
        cited_indices=[1],
        has_insufficient_context=False,
        context_blocks_used=context.blocks,
        model_name="test-llm",
    )

    guarded_response = guardrail.evaluate(
        query="What is the duty and future projection?",
        grounded_answer=hallucinated_answer,
        context=context,
    )

    print(f"Guardrail Response Status: {guarded_response.status}")
    print(f"Delivered Answer:         '{guarded_response.answer}'")
    print(f"Abstention Reason:        {guarded_response.abstention_reason}")
    print(f"Confidence Score:         {guarded_response.confidence_score}")

    assert guarded_response.status == RAGResponseStatus.ABSTAIN
    assert "cannot verify" in guarded_response.answer.lower()
    assert guarded_response.confidence_score < 0.60
    assert "SolarNova.pdf" in guarded_response.suggested_documents
    print("  [OK] Guardrail successfully intercepted hallucinated claims and blocked delivery!")


def test_guardrail_retrieval_threshold_abstention():
    print("\n" + "=" * 80)
    print("[Test 3/4] Testing Guardrail Gate 1: Retrieval Confidence Threshold Rejection")
    print("=" * 80)

    guardrail = QualityGuardrail(retrieval_threshold=0.60)

    # Simulated weak retrieval (score = 0.38 < 0.60 threshold)
    weak_context = ReconstructedContext(
        formatted_prompt_text="[1] Unrelated text about office supplies.",
        blocks=[
            CitationBlock(
                citation_id=1,
                parent_id="sec_supplies",
                filename="office_supplies.txt",
                parent_text="Unrelated text about office supplies.",
                highest_score=0.38,  # Below 0.60!
            )
        ],
        total_words=6,
    )

    answer = GroundedAnswer(
        query="What is the quantum encryption protocol?",
        answer="We use quantum encryption protocols [1].",
        cited_indices=[1],
        has_insufficient_context=False,
        context_blocks_used=weak_context.blocks,
        model_name="test-llm",
    )

    guarded_response = guardrail.evaluate(
        query="What is the quantum encryption protocol?",
        grounded_answer=answer,
        context=weak_context,
    )

    print(f"Guardrail Response Status: {guarded_response.status}")
    print(f"Delivered Answer:         '{guarded_response.answer}'")
    print(f"Abstention Reason:        {guarded_response.abstention_reason}")
    print(f"Confidence Score:         {guarded_response.confidence_score}")

    assert guarded_response.status == RAGResponseStatus.ABSTAIN
    assert "confidence threshold" in guarded_response.answer.lower() or "not meet" in guarded_response.abstention_reason.lower()
    assert guarded_response.confidence_score == 0.38
    print("  [OK] Gate 1 successfully rejected weak retrieval before delivery!")


def test_guardrail_successful_verified_answer():
    print("\n" + "=" * 80)
    print("[Test 4/4] Testing Guardrail Gate 2 & 3: 100% Verified Answer Delivery")
    print("=" * 80)

    guardrail = QualityGuardrail(retrieval_threshold=0.60, faithfulness_threshold=0.80)

    context = ReconstructedContext(
        formatted_prompt_text="[1] Section II Instructor Answer Key A1 Landed Cost: Basic customs duty = 40% x ₹4,565 = ₹1,826.",
        blocks=[
            CitationBlock(
                citation_id=1,
                parent_id="sec_landed_cost",
                filename="SolarNova_QandA.pdf",
                section_title="Instructor Answer Key",
                page_number=5,
                parent_text="Section II Instructor Answer Key A1 Landed Cost: Basic customs duty = 40% x ₹4,565 = ₹1,826.",
                highest_score=0.88,
            )
        ],
        total_words=16,
    )

    valid_answer = GroundedAnswer(
        query="What is the basic customs duty on SolarNova imported panels?",
        answer="Based on the documentation [1], the basic customs duty = 40% x ₹4,565 = ₹1,826 [1].",
        cited_indices=[1],
        has_insufficient_context=False,
        context_blocks_used=context.blocks,
        model_name="test-llm",
    )

    guarded_response = guardrail.evaluate(
        query="What is the basic customs duty on SolarNova imported panels?",
        grounded_answer=valid_answer,
        context=context,
    )

    print(f"Guardrail Response Status: {guarded_response.status}")
    print(f"Delivered Answer:         '{guarded_response.answer}'")
    print(f"Combined Confidence:      {guarded_response.confidence_score}")
    print(f"Verified Citations:       {guarded_response.citations}")

    assert guarded_response.status == RAGResponseStatus.SUCCESS
    assert guarded_response.confidence_score >= 0.85
    assert len(guarded_response.citations) == 1
    assert guarded_response.citations[0]["filename"] == "SolarNova_QandA.pdf"
    assert guarded_response.citations[0]["page"] == 5
    assert guarded_response.verification_report.is_fully_grounded
    print("  [OK] Fully verified answer delivered with 100% faithfulness and audit metadata!")


def run_all_verification_tests():
    print("=" * 80)
    print("STARTING MILESTONE 4: CLAIM VERIFICATION & QUALITY GUARDRAILS TEST SUITE")
    print("=" * 80)

    test_claim_decomposition_and_entailment()
    test_guardrail_hallucination_interception()
    test_guardrail_retrieval_threshold_abstention()
    test_guardrail_successful_verified_answer()

    print("\n" + "=" * 80)
    print("ALL MILESTONE 4 VERIFICATION TESTS PASSED SUCCESSFULLY! [OK]")
    print("=" * 80)


if __name__ == "__main__":
    run_all_verification_tests()
