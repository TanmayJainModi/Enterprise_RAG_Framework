"""
Content Hashing & Incremental Ingestion Engine (Phase 1: Task 1.3).

Purpose:
    Computes cryptographic SHA-256 fingerprints of documents to prevent redundant re-indexing and detect document revisions.
"""

import hashlib
from enum import Enum
from pathlib import Path
from typing import Optional
from uuid import UUID
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import Document

class IngestionAction(str, Enum):
    SKIP = "SKIP" # Identical hash already exists do nothing
    UPDATE = "UPDATE" # Same filename, but modified content hash. Bump version and re-index.
    INDEX_NEW = "INDEX_NEW" # Brand new file. Index fresh



class IngestionDecision(BaseModel):
    """Encapsulates the decision made by the incremental ingestion engine."""
    action: IngestionAction
    content_hash: str
    existing_document_id: Optional[UUID] = None
    target_version: int = 1
    reason: str


def compute_sha256(content: str | bytes) -> str:
    """Computes SHA-256 hash from a string or bytes in memory."""
    if isinstance(content, str):
        content = content.encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def compute_file_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """
    Computes SHA-256 hash by streaming chunks from disk. Memory-efficient: O(1) RAM usage regardless of file size.
    """

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found for hashing: {path}")

    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)

    return hasher.hexdigest()





async def evaluate_ingestion_action(
    session: AsyncSession,
    filename: str,
    content_hash: str,
    tenant_id: str = "default",
) -> IngestionDecision:

    """
    Evaluates whether a document should be indexed , updated or skipped.

    Rules:
    1. If content_hash exists for this tenant:
        -> SKIP (Identical content already indexed).
    2. If filename exists with a different hash:
        -> UPDATE (File was edited; bump version).
    3. If neither exists:
        -> INDEX_NEW (Fresh Document).
    """

    # 1. Check if exact identical content hash exists
    hash_query = select(Document).where(
        Document.content_hash == content_hash,
        Document.tenant_id == tenant_id,
    )
    result = await session.execute(hash_query)
    doc_with_same_hash = result.scalar_one_or_none()

    if doc_with_same_hash:
        return IngestionDecision(
            action = IngestionAction.SKIP,
            content_hash = content_hash,
            existing_document_id = doc_with_same_hash.id,
            target_version = doc_with_same_hash.version,
            reason = f"Document '{filename}' with identical SHA-256 hash already indexed. Skipping.",
        )


    # 2. Check if the same filename exists (meaning content was modified)
    name_query = (
        select(Document).where(
            Document.filename == filename,
            Document.tenant_id == tenant_id,
        )
        .order_by(Document.version.desc())
    )
    result = await session.execute(name_query)
    latest_doc_version = result.scalars().first()

    if latest_doc_version:
        new_version = latest_doc_version.version + 1
        return IngestionDecision(
            action = IngestionAction.UPDATE,
            content_hash = content_hash,
            existing_document_id = latest_doc_version.id,
            target_version=new_version,
            reason=f"Document '{filename}' content modified. Upgrading to version {new_version}",
        )


    # 3. Completely new document
    return IngestionDecision(
        action = IngestionAction.INDEX_NEW,
        content_hash = content_hash,
        existing_document_id=None,
        target_version=1,
        reason=f"New document '{filename}' detected. Proceeding with initial indexing.",
    )


    