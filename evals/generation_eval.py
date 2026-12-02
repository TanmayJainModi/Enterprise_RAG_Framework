"""
Generation Evaluation Engine & Groundedness Benchmarking (Task 5.3)

Evaluates:
1. Faithfulness (Claim-level entailment against cited context blocks)
2. Citation Integrity (Proportion of claims with valid [N] brackets)
3. Calibrated Abstention Accuracy (Must be 100% on unanswerable questions)
4. Hallucination Rate (Proportion of unsupported assertions)
"""

import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any

# Ensure offline HuggingFace cache is used immediately without network retries
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\huggingface")
os.environ.setdefault("TORCH_HOME", r"D:\PROJECTS\EnterpriseRAG\.cache\torch")

# Force UTF-8 on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import HierarchicalChunker
from app.retrieval.bm25 import SparseRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.generation.context import ContextReconstructor
from app.generation.generator import GroundedGenerator
from app.verification.guardrails import QualityGuardrail, RAGResponseStatus
from app.verification.claim_verifier import ClaimVerificationStatus


class GenerationBenchmarkHarness:
    """
    Executes end-to-end evaluation of generation quality, citation faithfulness,
    and calibrated abstention.
    """

    def __init__(self, dataset_path: Path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            self.dataset: List[Dict[str, Any]] = json.load(f)

        print(f"Loaded {len(self.dataset)} questions for generation benchmarking.")

        # Index SLA policy into BM25 for evaluation retrieval
        self.parser = DocumentParser()
        self.chunker = HierarchicalChunker(child_size=150, child_overlap=30, parent_max_size=800)
        self.sparse_retriever = SparseRetriever(persistence_path=r"D:\PROJECTS\EnterpriseRAG\.cache\bm25_eval_index.pkl")
        self.reranker = CrossEncoderReranker()
        self.reconstructor = ContextReconstructor()
        self.generator = GroundedGenerator()
        self.guardrail = QualityGuardrail(retrieval_threshold=0.60, faithfulness_threshold=0.80)

        self._prepare_index()

    def _prepare_index(self):
        corpus_path = Path(r"D:\PROJECTS\EnterpriseRAG\data\sample_docs\company_sla_policy.txt")
        parsed_doc = self.parser.parse_file(corpus_path, tenant_id="eval_tenant")
        chunks = self.chunker.chunk_document(parsed_doc)
        self.sparse_retriever.index_chunks(chunks)

    def evaluate_generation(self) -> Dict[str, Any]:
        """Runs the generation benchmark across all queries."""
        total_queries = len(self.dataset)
        answerable_count = 0
        unanswerable_count = 0

        correct_abstentions = 0
        successful_answers = 0

        total_claims = 0
        supported_claims = 0
        cited_claims = 0

        for item in self.dataset:
            query = item["question"]
            is_unanswerable = (item.get("ground_truth_doc") is None)

            if is_unanswerable:
                unanswerable_count += 1
            else:
                answerable_count += 1

            # 1. Retrieve candidates
            candidates = self.sparse_retriever.search(query=query, top_k=5, tenant_id="eval_tenant")
            reranked = self.reranker.rerank(query=query, candidates=candidates, top_n=3)

            # 2. Reconstruct parent context
            context = self.reconstructor.reconstruct(reranked)

            # 3. Generate answer
            grounded_answer = self.generator.generate(query=query, context=context)

            # 4. Guardrail audit
            guarded_response = self.guardrail.evaluate(
                query=query,
                grounded_answer=grounded_answer,
                context=context,
            )

            # Evaluation bookkeeping
            if is_unanswerable:
                # Must abstain
                if guarded_response.status == RAGResponseStatus.ABSTAIN:
                    correct_abstentions += 1
            else:
                # Answerable
                if guarded_response.status == RAGResponseStatus.SUCCESS:
                    successful_answers += 1
                    if guarded_response.verification_report:
                        rep = guarded_response.verification_report
                        total_claims += rep.total_claims
                        supported_claims += rep.supported_claims
                        for c in rep.claims:
                            if c.status == ClaimVerificationStatus.SUPPORTED:
                                cited_claims += 1
                else:
                    print(f"  [Notice] Answerable Query Abstention: '{query[:45]}...' -> Status: {guarded_response.status.value}, Reason: {guarded_response.abstention_reason}, Score: {guarded_response.confidence_score}")

        abstention_accuracy = correct_abstentions / unanswerable_count if unanswerable_count > 0 else 1.0
        answer_success_rate = successful_answers / answerable_count if answerable_count > 0 else 0.0
        faithfulness = (supported_claims / total_claims) if total_claims > 0 else 1.0
        hallucination_rate = 1.0 - faithfulness

        return {
            "total_benchmark_queries": total_queries,
            "answerable_queries": answerable_count,
            "unanswerable_queries": unanswerable_count,
            "abstention_accuracy": round(abstention_accuracy, 4),
            "answerable_success_rate": round(answer_success_rate, 4),
            "overall_faithfulness": round(faithfulness, 4),
            "hallucination_rate": round(hallucination_rate, 4),
            "total_verified_claims": total_claims,
            "supported_claims": supported_claims,
        }


def print_generation_table(metrics: Dict[str, Any]):
    """Prints Generation Quality & Guardrail Evaluation Report."""
    print("\n" + "=" * 80)
    print("      QUANTITATIVE GENERATION & GROUNDEDNESS BENCHMARK (Task 5.3)")
    print("=" * 80)
    print(f"Total Benchmark Queries:         {metrics['total_benchmark_queries']}")
    print(f"  • Answerable Queries:           {metrics['answerable_queries']}")
    print(f"  • Unanswerable Queries:         {metrics['unanswerable_queries']}")
    print("-" * 80)
    print(f"Calibrated Abstention Accuracy:  {metrics['abstention_accuracy']:.2%} (Target: 100% on unanswerables)")
    print(f"Answerable Task Success Rate:    {metrics['answerable_success_rate']:.2%}")
    print(f"Overall Claim Faithfulness:      {metrics['overall_faithfulness']:.2%}")
    print(f"Hallucination Rate:              {metrics['hallucination_rate']:.2%} (Target: < 5%)")
    print(f"Total Atomic Claims Audited:     {metrics['total_verified_claims']}")
    print(f"Total Supported Claims:          {metrics['supported_claims']}")
    print("=" * 80 + "\n")


def run_generation_benchmark():
    dataset_file = Path(r"D:\PROJECTS\EnterpriseRAG\evals\dataset.json")
    benchmark = GenerationBenchmarkHarness(dataset_file)
    metrics = benchmark.evaluate_generation()
    print_generation_table(metrics)
    return metrics


if __name__ == "__main__":
    run_generation_benchmark()
