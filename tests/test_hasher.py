"""Test suite for Content Hashing and Incremental Ingestion Engine (Task 1.3)."""

import sys
import asyncio
from pathlib import Path
from uuid import uuid4

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import delete
from app.database.connection import async_session_factory
from app.database.models import Document
from app.ingestion.hasher import (
    compute_sha256,
    compute_file_sha256,
    evaluate_ingestion_action,
    IngestionAction,
)


async def test_hasher_engine():
    print("=" * 65)
    print("RUNNING INCREMENTAL INGESTION & HASHING ENGINE TEST (TASK 1.3)")
    print("=" * 65)

    # 1. Test raw hashing
    sample_text = "Enterprise RAG Architecture Specification v1.0"
    hash_1 = compute_sha256(sample_text)
    print(f"\n[1/4] Testing SHA-256 string hashing:")
    print(f"  [OK] Input:  '{sample_text}'")
    print(f"  [OK] Hash:   {hash_1} (length: {len(hash_1)})")
    assert len(hash_1) == 64

    # 2. Test file streaming hash
    sample_file = Path("data/sample_docs/company_sla_policy.txt")
    file_hash = compute_file_sha256(sample_file)
    print(f"\n[2/4] Testing SHA-256 streaming file hashing:")
    print(f"  [OK] File:   {sample_file.name}")
    print(f"  [OK] Hash:   {file_hash}")
    assert len(file_hash) == 64

    # Connect to PostgreSQL to test the 3 decision scenarios
    test_tenant = f"test_tenant_{uuid4().hex[:6]}"
    test_filename = "service_policy.txt"
    initial_content = "Original Policy: Refund window is 30 days."
    initial_hash = compute_sha256(initial_content)

    async with async_session_factory() as session:
        try:
            # 3. Scenario A: Brand new document
            print(f"\n[3/4] Scenario A: Evaluating Fresh Document...")
            decision_1 = await evaluate_ingestion_action(
                session=session,
                filename=test_filename,
                content_hash=initial_hash,
                tenant_id=test_tenant,
            )
            print(f"  [OK] Action:         {decision_1.action}")
            print(f"  [OK] Target Version: {decision_1.target_version}")
            print(f"  [OK] Reason:         {decision_1.reason}")
            assert decision_1.action == IngestionAction.INDEX_NEW
            assert decision_1.target_version == 1

            # Simulate database insert after successful indexing
            doc_record = Document(
                filename=test_filename,
                content_hash=initial_hash,
                file_type="text",
                version=decision_1.target_version,
                tenant_id=test_tenant,
            )
            session.add(doc_record)
            await session.commit()
            print(f"  -> Simulated document saved to DB with ID: {doc_record.id}")

            # 4. Scenario B: Duplicate document re-uploaded
            print(f"\n[4/4] Scenario B: Evaluating Duplicate Upload (Same Hash)...")
            decision_2 = await evaluate_ingestion_action(
                session=session,
                filename=test_filename,
                content_hash=initial_hash,
                tenant_id=test_tenant,
            )
            print(f"  [OK] Action:         {decision_2.action}")
            print(f"  [OK] Reason:         {decision_2.reason}")
            assert decision_2.action == IngestionAction.SKIP
            assert decision_2.existing_document_id == doc_record.id

            # 5. Scenario C: Modified document (revision)
            print(f"\n[4/4] Scenario C: Evaluating Modified Revision (Different Hash)...")
            modified_content = "Revised Policy: Refund window extended to 60 days."
            modified_hash = compute_sha256(modified_content)

            decision_3 = await evaluate_ingestion_action(
                session=session,
                filename=test_filename,
                content_hash=modified_hash,
                tenant_id=test_tenant,
            )
            print(f"  [OK] Action:         {decision_3.action}")
            print(f"  [OK] Target Version: {decision_3.target_version}")
            print(f"  [OK] Reason:         {decision_3.reason}")
            assert decision_3.action == IngestionAction.UPDATE
            assert decision_3.target_version == 2

        finally:
            # Clean up test records
            await session.execute(
                delete(Document).where(Document.tenant_id == test_tenant)
            )
            await session.commit()
            print("\n  [OK] Cleaned up test records from database.")

    print("\n" + "=" * 65)
    print("ALL TASK 1.3 INCREMENTAL INGESTION CHECKS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(test_hasher_engine())
