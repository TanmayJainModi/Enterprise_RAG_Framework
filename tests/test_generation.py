"""
Milestone 3 Verification Test: Hierarchical Context Reconstruction & Grounded Generation
(Phase 3: Task 3.1 to 3.4)

Validates:
1. Expansion from child chunks to full parent generative sections
2. Overlapping parent context deduplication
3. Numbered citation block formatting [1], [2], [3]
4. Supported question grounding with inline bracket citations
5. Calibrated abstention (refusal to hallucinate on missing context)
6. Zero-context immediate abstention
"""

import sys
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
from app.generation.context import ContextReconstructor, ReconstructedContext
from app.generation.generator import GroundedGenerator


def test_grounded_generation_pipeline():
    print("=" * 80)
    print("RUNNING MILESTONE 3: HIERARCHICAL CONTEXT & GROUNDED GENERATION VERIFICATION")
    print("=" * 80)

    # 1. Setup isolated test environment
    test_tenant = f"tenant_m3_{uuid4().hex[:6]}"
    test_bm25_path = Path(r"D:\PROJECTS\EnterpriseRAG\.cache\bm25_test_gen.pkl")
    if test_bm25_path.exists():
        test_bm25_path.unlink()

    print(f"\n[Step 1] Initializing Pipeline Engines for Tenant: '{test_tenant}'...")
    parser = DocumentParser()
    chunker = HierarchicalChunker(child_size=150, child_overlap=30, parent_max_size=800)
    dense_retriever = DenseRetriever()
    sparse_retriever = SparseRetriever(persistence_path=str(test_bm25_path))
    fusion_engine = ReciprocalRankFusion()
    reranker = CrossEncoderReranker()

    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion_engine=fusion_engine,
        reranker=reranker,
        candidates_fused=20,
        final_reranked=5,
    )
    reconstructor = ContextReconstructor(max_context_words=3000)
    generator = GroundedGenerator()

    try:
        # 2. Ingest test document
        pdf_path = Path("SolarNova_Final_Question_and_Answer.pdf")
        assert pdf_path.exists(), f"File not found: {pdf_path}"

        print(f"\n[Step 2] Indexing Sample Document: {pdf_path.name}...")
        parsed_doc = parser.parse_file(pdf_path, tenant_id=test_tenant, version=1)
        chunks = chunker.chunk_document(parsed_doc)
        dense_retriever.index_chunks(chunks)
        sparse_retriever.index_chunks(chunks)
        print(f"  [OK] Indexed {len(chunks)} chunks into Qdrant & BM25.")

        # 3. Test Supported Question (Grounding & Inline Citations)
        print("\n" + "-" * 80)
        print("[Step 3] Testing Supported Question (Grounding + Inline Citations)")
        supported_query = "What is the basic customs duty on imported solar panels and how is landed cost calculated?"
        print(f"  Query: '{supported_query}'")

        # Retrieve Top-5 child chunks
        retrieved_chunks = hybrid_retriever.retrieve(
            query=supported_query,
            tenant_id=test_tenant,
            top_k=5,
        )
        assert len(retrieved_chunks) > 0, "Retrieval returned 0 chunks!"
        print(f"  [Retriever]: Found {len(retrieved_chunks)} relevant child chunks.")

        # Reconstruct & Deduplicate Parent Context
        reconstructed = reconstructor.reconstruct(retrieved_chunks)
        print(f"  [Reconstructor]: Formatted {len(reconstructed.blocks)} deduplicated citation blocks ({reconstructed.total_words} words).")
        for b in reconstructed.blocks:
            print(f"    Block [{b.citation_id}]: {b.filename} | {b.section_title or 'Untitled'} (Score: {b.highest_score:.4f})")
            print(f"      Matched Child Chunks: {b.matched_child_ids}")
        assert len(reconstructed.blocks) > 0, "Context reconstruction yielded 0 blocks!"

        # Generate Grounded Answer
        result_a = generator.generate(query=supported_query, context=reconstructed)
        print(f"\n  [Generated Answer]:\n  {result_a.answer}\n")
        print(f"  Cited Indices: {result_a.cited_indices}")
        print(f"  Abstention Flag: {result_a.has_insufficient_context}")
        print(f"  Blocks Used in Answer: {[b.citation_id for b in result_a.context_blocks_used]}")

        # Assertions
        assert not result_a.has_insufficient_context, "Model incorrectly abstained on supported question!"
        assert len(result_a.cited_indices) > 0, "Model failed to provide inline bracket citations!"
        assert all(idx in [b.citation_id for b in reconstructed.blocks] for idx in result_a.cited_indices), "Model cited non-existent block ID!"
        print("  [OK] Supported question generated with strict factual grounding and valid citations!")

        # 4. Test Unsupported Question (Anti-Hallucination & Calibrated Abstention)
        print("\n" + "-" * 80)
        print("[Step 4] Testing Unsupported Question (Calibrated Abstention)")
        unsupported_query = "What was the founder of SolarNova's favourite high school soccer team?"
        print(f"  Query: '{unsupported_query}'")

        # Retrieve chunks (unsupported question will retrieve low-scoring irrelevant text)
        retrieved_unsupported = hybrid_retriever.retrieve(
            query=unsupported_query,
            tenant_id=test_tenant,
            top_k=3,
        )
        reconstructed_unsupported = reconstructor.reconstruct(retrieved_unsupported)

        result_b = generator.generate(query=unsupported_query, context=reconstructed_unsupported)
        print(f"\n  [Generated Answer]:\n  {result_b.answer}\n")
        print(f"  Abstention Flag: {result_b.has_insufficient_context}")

        # Assertions
        assert result_b.has_insufficient_context, "Model failed to abstain on unsupported question!"
        assert "sufficient information" in result_b.answer.lower() or "not mentioned" in result_b.answer.lower() or "not meet" in result_b.answer.lower(), (
            "Model response did not contain standard abstention phrase!"
        )
        print("  [OK] Unsupported question correctly triggered calibrated abstention without hallucinating!")

        # 5. Test Zero-Context Fast Abstention
        print("\n" + "-" * 80)
        print("[Step 5] Testing Zero-Context Immediate Abstention")
        empty_context = ReconstructedContext(formatted_prompt_text="", blocks=[], total_words=0)
        result_c = generator.generate(query="Any random query", context=empty_context)
        assert result_c.has_insufficient_context, "Failed to abstain on empty context!"
        assert len(result_c.cited_indices) == 0, "Empty context should have 0 citations!"
        print(f"  [OK] Zero-context short-circuit verified: '{result_c.answer}'")

        print("\n" + "=" * 80)
        print("ALL MILESTONE 3 GENERATION & CITATION TESTS PASSED SUCCESSFULLY! [OK]")
        print("=" * 80)

    finally:
        # Clean up test BM25 index
        if test_bm25_path.exists():
            test_bm25_path.unlink()
            print("\n  [OK] Cleaned up temporary test BM25 index.")


if __name__ == "__main__":
    test_grounded_generation_pipeline()
