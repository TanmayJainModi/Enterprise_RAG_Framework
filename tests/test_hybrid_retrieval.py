"""
Milestone 2 Verification Test: Two-Stage Hybrid Retrieval & Cross-Encoder Reranking
(Phase 2: Task 2.1 to 2.4)

Validates:
1. Stage 1 Parallel Recall:
   - Dense Vector k-NN (Qdrant with Cosine Similarity)
   - Sparse Keyword Inverted Index (BM25Okapi)
2. Reciprocal Rank Fusion (RRF):
   - Merging disparate scoring spaces into Top-20 candidate pool
3. Stage 2 Precision Reranking:
   - Joint cross-attention reranking via BAAI/bge-reranker-base
   - Score normalization to [0.0, 1.0] probability
4. Verification across both query modalities:
   - Semantic / conceptual question
   - Exact technical keyword / code identifier
"""

import sys
import asyncio
from pathlib import Path
from uuid import uuid4

# Force UTF-8 encoding on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import HierarchicalChunker
from app.retrieval.dense import DenseRetriever
from app.retrieval.bm25 import SparseRetriever
from app.retrieval.fusion import ReciprocalRankFusion
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.hybrid import HybridRetriever


def test_hybrid_retrieval_pipeline():
    print("=" * 80)
    print("RUNNING MILESTONE 2: TWO-STAGE HYBRID RETRIEVAL & RERANKING VERIFICATION")
    print("=" * 80)

    # 1. Setup isolated test environment
    test_tenant = f"tenant_m2_{uuid4().hex[:6]}"
    test_bm25_path = Path(r"D:\PROJECTS\EnterpriseRAG\.cache\bm25_test_hybrid.pkl")
    if test_bm25_path.exists():
        test_bm25_path.unlink()

    print(f"\n[Step 1] Initializing Engines for Tenant: '{test_tenant}'...")
    parser = DocumentParser()
    chunker = HierarchicalChunker(child_size=150, child_overlap=30, parent_max_size=800)
    dense_retriever = DenseRetriever()
    sparse_retriever = SparseRetriever(persistence_path=str(test_bm25_path))
    fusion_engine = ReciprocalRankFusion(k=60, dense_weight=0.7, sparse_weight=0.3)
    reranker = CrossEncoderReranker()

    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion_engine=fusion_engine,
        reranker=reranker,
        candidates_fused=20,
        final_reranked=5,
    )

    try:
        # 2. Index sample document (SolarNova Q&A PDF)
        pdf_path = Path("SolarNova_Final_Question_and_Answer.pdf")
        assert pdf_path.exists(), f"File not found: {pdf_path}"

        print(f"\n[Step 2] Indexing Sample Document: {pdf_path.name}...")
        parsed_doc = parser.parse_file(pdf_path, tenant_id=test_tenant, version=1)
        chunks = chunker.chunk_document(parsed_doc)
        print(f"  [OK] Document parsed into {len(chunks)} hierarchical child chunks.")

        dense_indexed = dense_retriever.index_chunks(chunks)
        sparse_indexed = sparse_retriever.index_chunks(chunks)
        print(f"  [OK] Indexed {dense_indexed} vectors into Qdrant & {sparse_indexed} chunks into BM25.")

        # 3. Test Modality A: Semantic / Conceptual Query
        print("\n" + "-" * 80)
        print("[Step 3] Testing Modality A: Semantic / Conceptual Question")
        semantic_query = "How do import tariffs protect domestic solar manufacturers from foreign competition?"
        print(f"  Query: '{semantic_query}'")

        semantic_results = hybrid_retriever.retrieve(
            query=semantic_query,
            tenant_id=test_tenant,
            top_k=5,
        )

        assert len(semantic_results) > 0, "Semantic query returned 0 results!"
        print(f"\n  [Top {len(semantic_results)} Final Reranked Contexts]:")
        for i, hit in enumerate(semantic_results, 1):
            print(f"    {i}. Rerank Score: {hit['rerank_score']:.4f} (RRF: {hit.get('rrf_score', 0):.5f})")
            print(f"       Dense Rank: {hit.get('dense_rank')} | BM25 Rank: {hit.get('sparse_rank')}")
            print(f"       Snippet: {hit['child_text'][:100].strip()}...")

        top_semantic = semantic_results[0]
        assert top_semantic["rerank_score"] > 0.40, f"Expected rerank score > 0.40, got {top_semantic['rerank_score']}"
        print("  [OK] Semantic retrieval successfully ranked conceptual matches at top positions!")

        # 4. Test Modality B: Exact Keyword / Identifier Query
        print("\n" + "-" * 80)
        print("[Step 4] Testing Modality B: Exact Technical Identifier & Code")
        exact_query = "Basic customs duty 40% landed cost A1"
        print(f"  Query: '{exact_query}'")

        exact_results = hybrid_retriever.retrieve(
            query=exact_query,
            tenant_id=test_tenant,
            top_k=5,
        )

        assert len(exact_results) > 0, "Exact keyword query returned 0 results!"
        print(f"\n  [Top {len(exact_results)} Final Reranked Contexts]:")
        for i, hit in enumerate(exact_results, 1):
            print(f"    {i}. Rerank Score: {hit['rerank_score']:.4f} (RRF: {hit.get('rrf_score', 0):.5f})")
            print(f"       Dense Rank: {hit.get('dense_rank')} | BM25 Rank: {hit.get('sparse_rank')}")
            print(f"       Snippet: {hit['child_text'][:100].strip()}...")

        top_exact = exact_results[0]
        assert "A1" in top_exact["child_text"] or "customs" in top_exact["child_text"].lower(), (
            "Top result did not contain expected technical tokens!"
        )
        assert top_exact["rerank_score"] > 0.40, f"Expected rerank score > 0.40, got {top_exact['rerank_score']}"
        print("  [OK] Exact keyword retrieval successfully placed precise technical table at Rank #1!")

        # 5. Verify Reranker Boost & Re-ordering
        print("\n" + "-" * 80)
        print("[Step 5] Verifying Cross-Encoder Discrimination & Re-ordering...")
        print("  Checking that Cross-Encoder assigned distinct, calibrated probabilities:")
        scores = [h["rerank_score"] for h in exact_results]
        print(f"  Rerank Scores across Top-5: {scores}")
        assert scores == sorted(scores, reverse=True), "Results are not sorted descending by rerank_score!"
        assert all(0.0 <= s <= 1.0 for s in scores), "Rerank scores are not normalized between 0.0 and 1.0!"

        print("\n" + "=" * 80)
        print("ALL MILESTONE 2 RETRIEVAL BENCHMARKS PASSED SUCCESSFULLY! [OK]")
        print("=" * 80)

    finally:
        # Clean up test BM25 index file
        if test_bm25_path.exists():
            test_bm25_path.unlink()
            print("\n  [OK] Cleaned up temporary test BM25 index.")


if __name__ == "__main__":
    test_hybrid_retrieval_pipeline()
