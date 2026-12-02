"""
Milestone 1 Verification Test: End-to-End Ingestion, Dual Indexing & Incremental Logic
(Phase 1: Task 1.1 to 1.4)

Validates:
1. Multi-format parsing (MD, TXT, PDF)
2. Hasher lifecycle:
   - INDEX_NEW on initial document
   - SKIP on identical re-upload
   - UPDATE on modified document content (version bump)
3. Hierarchical Parent-Child chunking
4. Dual indexing parity (Qdrant Dense count == BM25 Sparse count)
5. Live search verification across both Dense and Sparse engines
"""

import sys
import asyncio
from pathlib import Path
from uuid import uuid4

# Force UTF-8 on Windows console output to prevent CP1252 charmap encode crashes on symbols like ₹
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select, delete
from app.database.connection import async_session_factory
from app.database.models import Document, DocumentChunk
from app.ingestion.hasher import (
    compute_file_sha256,
    evaluate_ingestion_action,
    IngestionAction,
)
from app.ingestion.parser import DocumentParser
from app.ingestion.chunker import HierarchicalChunker
from app.retrieval.dense import DenseRetriever
from app.retrieval.bm25 import SparseRetriever


async def run_milestone1_verification():
    print("=" * 75)
    print("RUNNING MILESTONE 1 VERIFICATION: END-TO-END INGESTION & DUAL INDEXING")
    print("=" * 75)

    # 1. Initialize Pipeline Engines
    print("\n[Step 1] Initializing Pipeline Engines...")
    test_bm25_path = Path(r"D:\PROJECTS\EnterpriseRAG\.cache\bm25_test_index.pkl")
    if test_bm25_path.exists():
        test_bm25_path.unlink()

    parser = DocumentParser()
    chunker = HierarchicalChunker(child_size=150, child_overlap=30, parent_max_size=800)
    dense_retriever = DenseRetriever()
    sparse_retriever = SparseRetriever(persistence_path=str(test_bm25_path))

    # Use a unique test tenant to isolate this test run in PostgreSQL & Qdrant
    test_tenant = f"tenant_m1_{uuid4().hex[:6]}"
    print(f"  [OK] Using test tenant isolation: '{test_tenant}'")

    # Clean up any residual test records from previous aborted runs
    async with async_session_factory() as pre_session:
        await pre_session.execute(delete(Document).where(Document.tenant_id.like("tenant_m1_%")))
        await pre_session.commit()

    test_files = [
        ("enterprise_rag_specification.md", test_tenant, 1),
        ("data/sample_docs/company_sla_policy.txt", test_tenant, 1),
        ("SolarNova_Final_Question_and_Answer.pdf", test_tenant, 1),
    ]

    total_chunks_indexed = 0

    # 2. Ingest 3 real documents (Testing INDEX_NEW)
    print("\n[Step 2] Ingesting 3 Real Documents (Testing INDEX_NEW)...")
    async with async_session_factory() as session:
        for rel_path, tenant_id, version in test_files:
            file_path = Path(rel_path)
            assert file_path.exists(), f"File not found: {file_path}"

            print(f"\n---> Document: {file_path.name}")
            file_hash = compute_file_sha256(file_path)
            print(f"     SHA-256: {file_hash[:16]}...")

            decision = await evaluate_ingestion_action(
                session=session,
                filename=file_path.name,
                content_hash=file_hash,
                tenant_id=tenant_id,
            )
            print(f"     Hasher Action: {decision.action} (Target Version: {decision.target_version})")
            assert decision.action == IngestionAction.INDEX_NEW, f"Expected INDEX_NEW, got {decision.action}"

            # Parse document
            parsed_doc = parser.parse_file(file_path, tenant_id=tenant_id, version=decision.target_version)
            print(f"     Parsed: {len(parsed_doc.sections)} sections, {len(parsed_doc.raw_text)} chars")

            # Chunk document
            chunks = chunker.chunk_document(parsed_doc)
            print(f"     Chunked: {len(chunks)} hierarchical child chunks")

            # Index to Qdrant (Dense)
            dense_indexed = dense_retriever.index_chunks(chunks)
            print(f"     Qdrant Dense: Indexed {dense_indexed} vectors")

            # Index to BM25 (Sparse)
            sparse_indexed = sparse_retriever.index_chunks(chunks)
            print(f"     BM25 Sparse:  Indexed {sparse_indexed} chunks")

            # Verify Parity
            assert dense_indexed == len(chunks), f"Qdrant indexed {dense_indexed} != chunks {len(chunks)}"
            assert sparse_indexed == len(chunks), f"BM25 indexed {sparse_indexed} != chunks {len(chunks)}"

            total_chunks_indexed += len(chunks)

            # Persist to PostgreSQL
            doc_record = Document(
                filename=file_path.name,
                content_hash=file_hash,
                file_type=parsed_doc.file_type,
                version=decision.target_version,
                tenant_id=tenant_id,
            )
            session.add(doc_record)
            await session.flush()  # Flush to get doc_record.id

            db_chunks = [
                DocumentChunk(
                    document_id=doc_record.id,
                    chunk_index=c.chunk_index,
                    parent_id=c.parent_id,
                    child_text=c.child_text,
                    parent_text=c.parent_text,
                    token_count=c.token_count,
                    chunk_metadata=c.metadata,
                )
                for c in chunks
            ]
            session.add_all(db_chunks)
            await session.commit()
            print(f"     PostgreSQL: Saved Document record {doc_record.id} with {len(db_chunks)} chunks.")

    print(f"\n[OK] Phase 1 Ingestion Complete. Total chunks indexed: {total_chunks_indexed}")

    # 3. Test Deduplication (Testing SKIP)
    print("\n[Step 3] Testing Idempotent Deduplication (Re-uploading with identical hash)...")
    async with async_session_factory() as session:
        sla_path = Path("data/sample_docs/company_sla_policy.txt")
        same_hash = compute_file_sha256(sla_path)

        dup_decision = await evaluate_ingestion_action(
            session=session,
            filename=sla_path.name,
            content_hash=same_hash,
            tenant_id=test_tenant,
        )
        print(f"     Hasher Action: {dup_decision.action}")
        print(f"     Reason:        {dup_decision.reason}")
        assert dup_decision.action == IngestionAction.SKIP
        print("  [OK] Deduplication verified: Identical file correctly skipped!")

    # 4. Test Document Revision (Testing UPDATE with modified content)
    print("\n[Step 4] Testing Document Revision (Slightly changing raw document)...")
    sla_path = Path("data/sample_docs/company_sla_policy.txt")
    original_sla_content = sla_path.read_text(encoding="utf-8")

    try:
        # Append a new section to simulate an edit by the policy team
        modified_content = original_sla_content + "\n\n## 6. Extended Enterprise Cloud SLA Guarantee\nAll Tier-1 customers are guaranteed 99.999% uptime with 15-minute priority incident response."
        sla_path.write_text(modified_content, encoding="utf-8")

        new_hash = compute_file_sha256(sla_path)
        print(f"     Modified File Hash: {new_hash[:16]}...")
        assert new_hash != same_hash, "Hash should be different after file modification!"

        async with async_session_factory() as session:
            update_decision = await evaluate_ingestion_action(
                session=session,
                filename=sla_path.name,
                content_hash=new_hash,
                tenant_id=test_tenant,
            )
            print(f"     Hasher Action:  {update_decision.action}")
            print(f"     Target Version: {update_decision.target_version}")
            print(f"     Reason:         {update_decision.reason}")
            assert update_decision.action == IngestionAction.UPDATE
            assert update_decision.target_version == 2

            # Index the updated document version
            parsed_update = parser.parse_file(sla_path, tenant_id=test_tenant, version=update_decision.target_version)
            updated_chunks = chunker.chunk_document(parsed_update)
            dense_retriever.index_chunks(updated_chunks)
            sparse_retriever.index_chunks(updated_chunks)

            # Record version 2 in PostgreSQL
            v2_record = Document(
                filename=sla_path.name,
                content_hash=new_hash,
                file_type=parsed_update.file_type,
                version=update_decision.target_version,
                tenant_id=test_tenant,
            )
            session.add(v2_record)
            await session.commit()
            print("  [OK] Revision verified: Modified document bumped to Version 2 and re-indexed!")

    finally:
        # Revert file back to original pristine condition
        sla_path.write_text(original_sla_content, encoding="utf-8")
        print("  [OK] Reverted company_sla_policy.txt back to original pristine state.")

    # 5. Live Retrieval Verification
    print("\n[Step 5] Verifying Live Dual Retrieval on Indexed Data...")
    test_query = "What is the warranty period for SolarNova panels?"
    print(f"  Test Query: '{test_query}' (Tenant: {test_tenant})")

    # Dense Search
    dense_hits = dense_retriever.search(query=test_query, top_k=3, tenant_id=test_tenant)
    print(f"\n  [Dense Qdrant Results]: {len(dense_hits)} matches found")
    for idx, hit in enumerate(dense_hits, 1):
        print(f"    {idx}. Score: {hit['score']:.4f} | Chunk ID: {hit['chunk_id']}")
        print(f"       Child Snippet: {hit['child_text'][:80]}...")
        print(f"       Parent Context: {hit['parent_text'][:80]}...")
    assert len(dense_hits) > 0, "Dense search failed to return hits!"
    assert dense_hits[0]["score"] > 0.50, f"Dense top score too low: {dense_hits[0]['score']}"

    # Sparse BM25 Search
    sparse_hits = sparse_retriever.search(query=test_query, top_k=3, tenant_id=test_tenant)
    print(f"\n  [Sparse BM25 Results]: {len(sparse_hits)} matches found")
    for idx, hit in enumerate(sparse_hits, 1):
        print(f"    {idx}. BM25 Score: {hit['score']:.4f} | Chunk ID: {hit['chunk_id']}")
        print(f"       Child Snippet: {hit['child_text'][:80]}...")
    assert len(sparse_hits) > 0, "Sparse BM25 search failed to return hits!"

    # Clean up test tenant records in Postgres to keep DB clean
    async with async_session_factory() as session:
        await session.execute(delete(Document).where(Document.tenant_id == test_tenant))
        await session.commit()
        print(f"\n  [OK] Cleaned up temporary test records for tenant '{test_tenant}'.")

    print("\n" + "=" * 75)
    print("ALL MILESTONE 1 VERIFICATION TESTS PASSED SUCCESSFULLY! [OK]")
    print("=" * 75)


if __name__ == "__main__":
    asyncio.run(run_milestone1_verification())
