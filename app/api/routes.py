"""
Production REST Endpoints for Enterprise RAG (Task 4.4 & Phase 5)

Routes:
- POST /v1/ingest: Multi-format document upload, content hashing, and dual indexing
- POST /v1/ask: End-to-end question answering pipeline with citation guardrails
- GET /v1/health: Qdrant and PostgreSQL health probes
"""

import os
import socket
import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from sqlalchemy import select, text
import httpx

from app.database.connection import async_session_factory, is_postgres_available
from app.database.models import Document, DocumentChunk
from app.ingestion.parser import DocumentParser
from app.ingestion.hasher import compute_file_sha256, evaluate_ingestion_action, IngestionAction
from app.ingestion.chunker import HierarchicalChunker
from app.retrieval.hybrid import HybridRetriever
from app.generation.context import ContextReconstructor
from app.generation.generator import GroundedGenerator
from app.verification.guardrails import QualityGuardrail, GuardedRAGResponse, RAGResponseStatus
from app.telemetry.tracker import StageTimer
from app.api.schemas import AskRequest, IngestResponse, HealthResponse

router = APIRouter(prefix="/v1", tags=["Enterprise RAG Service"])

# Lazy singletons for memory and startup efficiency
_parser: Optional[DocumentParser] = None
_chunker: Optional[HierarchicalChunker] = None
_hybrid_retriever: Optional[HybridRetriever] = None
_context_reconstructor: Optional[ContextReconstructor] = None
_generator: Optional[GroundedGenerator] = None
_guardrail: Optional[QualityGuardrail] = None


def get_parser() -> DocumentParser:
    global _parser
    if _parser is None:
        _parser = DocumentParser()
    return _parser


def get_chunker() -> HierarchicalChunker:
    global _chunker
    if _chunker is None:
        _chunker = HierarchicalChunker(child_size=150, child_overlap=30, parent_max_size=800)
    return _chunker


def get_hybrid_retriever() -> HybridRetriever:
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = HybridRetriever()
    return _hybrid_retriever


def get_context_reconstructor() -> ContextReconstructor:
    global _context_reconstructor
    if _context_reconstructor is None:
        _context_reconstructor = ContextReconstructor()
    return _context_reconstructor


def get_generator() -> GroundedGenerator:
    global _generator
    if _generator is None:
        _generator = GroundedGenerator()
    return _generator


def get_guardrail() -> QualityGuardrail:
    global _guardrail
    if _guardrail is None:
        _guardrail = QualityGuardrail()
    return _guardrail


@router.get("/health", response_model=HealthResponse)
def health_check():
    """
    Readiness and liveness probe for PostgreSQL and Qdrant.
    """
    pg_ok = is_postgres_available(timeout=0.5)

    qdrant_ok = False
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
    try:
        with socket.create_connection((qdrant_host, qdrant_port), timeout=0.5):
            qdrant_ok = True
    except OSError:
        pass

    overall_status = "HEALTHY" if (pg_ok and qdrant_ok) else "DEGRADED"

    return HealthResponse(
        status=overall_status,
        postgres_connected=pg_ok,
        qdrant_connected=qdrant_ok,
    )


def validate_document_file(filename: str) -> str:
    """Validates that uploaded file extension is supported."""
    supported_extensions = {".pdf", ".md", ".txt"}
    file_ext = Path(filename).suffix.lower()
    if file_ext not in supported_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file_ext}'. Supported formats: {list(supported_extensions)}",
        )
    return file_ext


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(
    file: UploadFile = File(..., description="Document file to index (PDF, MD, TXT)"),
    tenant_id: str = Form("default", description="Tenant isolation identifier"),
    version: int = Form(1, description="Document revision version"),
):
    """
    Multi-format document ingestion pipeline:
    1. Saves uploaded stream to temporary disk location
    2. Computes streaming SHA-256 fingerprint
    3. Evaluates duplicate/update status against PostgreSQL
    4. Slices document into Hierarchical Parent-Child chunks
    5. Dual-indexes child chunks into Qdrant (Dense) and BM25 (Sparse)
    6. Persists document metadata into PostgreSQL
    """
    file_ext = validate_document_file(file.filename)

    # Save file to a secure temporary file
    temp_dir = Path(tempfile.gettempdir()) / "enterprise_rag_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_file_path = temp_dir / file.filename

    try:
        with open(temp_file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # 1. Compute content hash
        content_hash = compute_file_sha256(temp_file_path)

        async with async_session_factory() as session:
            # 2. Check if identical document already exists
            decision = await evaluate_ingestion_action(
                session=session,
                filename=file.filename,
                content_hash=content_hash,
                tenant_id=tenant_id,
            )

            if decision.action == IngestionAction.SKIP:
                return IngestResponse(
                    status="SKIPPED",
                    filename=file.filename,
                    content_hash=content_hash,
                    file_type=file_ext.replace(".", ""),
                    tenant_id=tenant_id,
                    version=decision.target_version,
                    total_chunks=0,
                    message="Identical document hash already indexed for this tenant. Skipped re-indexing.",
                )

            # 3. Parse document
            parser = get_parser()
            parsed_doc = parser.parse_file(
                temp_file_path,
                tenant_id=tenant_id,
                version=decision.target_version,
            )

            # 4. Hierarchical Chunking
            chunker = get_chunker()
            chunks = chunker.chunk_document(parsed_doc)

            # 5. Dual Indexing
            retriever = get_hybrid_retriever()
            retriever.dense_retriever.index_chunks(chunks)
            retriever.sparse_retriever.index_chunks(chunks)

            # 6. Save records in PostgreSQL
            doc_record = Document(
                filename=file.filename,
                content_hash=content_hash,
                file_type=parsed_doc.file_type,
                version=decision.target_version,
                tenant_id=tenant_id,
            )
            session.add(doc_record)
            await session.flush()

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

            return IngestResponse(
                status="INDEXED" if decision.action == IngestionAction.INDEX_NEW else "UPDATED",
                filename=file.filename,
                content_hash=content_hash,
                file_type=parsed_doc.file_type,
                tenant_id=tenant_id,
                version=decision.target_version,
                total_chunks=len(chunks),
                message=f"Document successfully indexed into Qdrant & BM25 with {len(chunks)} chunks.",
            )

    finally:
        if temp_file_path.exists():
            temp_file_path.unlink()


@router.post("/ask", response_model=GuardedRAGResponse)
def ask_question(request: AskRequest):
    """
    End-to-End Enterprise RAG Pipeline:
    1. Hybrid Retrieval (Qdrant Dense + BM25 Sparse + RRF)
    2. Cross-Encoder Precision Reranking (bge-reranker-base)
    3. Fail-Fast Check: Early abstention if top candidate score is below threshold
    4. Hierarchical Context Reconstruction & Deduplication
    5. Grounded Generation with mandatory bracket citations [1], [2]
    6. Quality Guardrail: Claim-level entailment and hallucination audit
    """
    timer = StageTimer()

    # 1. Retrieve & Rerank (tracks dense, bm25, rrf, and rerank)
    retriever = get_hybrid_retriever()
    retrieved_chunks = retriever.retrieve(
        query=request.query,
        tenant_id=request.tenant_id,
        top_k=request.top_k,
        timer=timer,
    )

    # 2. Reconstruct Parent Context
    with timer.stage("context_expansion"):
        reconstructor = get_context_reconstructor()
        reconstructed_context = reconstructor.reconstruct(retrieved_chunks)

    # 3. Generate Grounded Answer
    with timer.stage("generation"):
        generator = get_generator()
        grounded_answer = generator.generate(
            query=request.query,
            context=reconstructed_context,
        )

    # 4. Apply Quality Guardrail & Claim-Level Entailment Verification
    with timer.stage("verification"):
        guardrail = get_guardrail()
        guarded_response = guardrail.evaluate(
            query=request.query,
            grounded_answer=grounded_answer,
            context=reconstructed_context,
        )

    # 5. Attach telemetry latency profile
    guarded_response.latency_ms = timer.get_summary().to_dict()

    return guarded_response
