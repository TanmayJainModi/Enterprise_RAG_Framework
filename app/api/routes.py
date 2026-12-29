"""
Production REST Endpoints for Enterprise RAG (Task 4.4 & Phase 5)

Routes:
- POST /v1/ingest: Multi-format document upload, content hashing, and dual indexing
- POST /v1/ask: End-to-end question answering pipeline with citation guardrails
- POST /v1/ingest/stream, POST /v1/ask/stream: Same pipelines, reporting each stage live (NDJSON)
- GET /v1/documents, DELETE /v1/documents: List a workspace's documents, or remove one
- GET /v1/config: Active pipeline settings, shown in the dashboard
- GET /v1/health: Qdrant and PostgreSQL health probes
"""

import os
import json
import queue
import socket
import asyncio
import logging
import shutil
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import delete, func, select

from app.api import demo
from app.database.connection import async_session_factory, is_postgres_available
from app.database.models import Document, DocumentChunk
from app.ingestion.parser import DocumentParser
from app.ingestion.hasher import compute_file_sha256, evaluate_ingestion_action, IngestionAction
from app.ingestion.chunker import HierarchicalChunker
from app.ingestion.summarizer import DocumentSummarizer
from app.retrieval.hybrid import HybridRetriever, graph_search_enabled
from app.generation import llm
from app.generation.context import ContextReconstructor
from app.generation.generator import GroundedGenerator
from app.verification.guardrails import QualityGuardrail, GuardedRAGResponse, RAGResponseStatus
from app.telemetry.tracker import StageTimer
from app.api.schemas import AskRequest, DocumentInfo, IngestResponse, HealthResponse

logger = logging.getLogger(__name__)

CHILD_SIZE = 150
CHILD_OVERLAP = 30
PARENT_MAX_SIZE = 800
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))

router = APIRouter(prefix="/v1", tags=["Enterprise RAG Service"])

# Lazy singletons for memory and startup efficiency
_parser: Optional[DocumentParser] = None
_chunker: Optional[HierarchicalChunker] = None
_summarizer: Optional[DocumentSummarizer] = None
_hybrid_retriever: Optional[HybridRetriever] = None
_context_reconstructor: Optional[ContextReconstructor] = None
_generator: Optional[GroundedGenerator] = None
_guardrail: Optional[QualityGuardrail] = None

# Stops concurrent first requests from each loading the models
_retriever_lock = threading.Lock()


def get_parser() -> DocumentParser:
    global _parser
    if _parser is None:
        _parser = DocumentParser()
    return _parser


def get_chunker() -> HierarchicalChunker:
    global _chunker
    if _chunker is None:
        _chunker = HierarchicalChunker(
            child_size=CHILD_SIZE,
            child_overlap=CHILD_OVERLAP,
            parent_max_size=PARENT_MAX_SIZE,
        )
    return _chunker


def get_summarizer() -> DocumentSummarizer:
    global _summarizer
    if _summarizer is None:
        _summarizer = DocumentSummarizer()
    return _summarizer


def get_hybrid_retriever() -> HybridRetriever:
    global _hybrid_retriever
    with _retriever_lock:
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


@router.get("/config")
def pipeline_config() -> Dict[str, Any]:
    """Settings the pipeline runs with. Does not load any models."""
    return {
        "child_words": CHILD_SIZE,
        "child_overlap_words": CHILD_OVERLAP,
        "parent_max_words": PARENT_MAX_SIZE,
        "embedding_model": os.getenv("DENSE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        "vector_dim": int(os.getenv("DENSE_VECTOR_DIM", 384)),
        "reranker_model": os.getenv("CROSS_ENCODER_RERANKER_MODEL", "BAAI/bge-reranker-base"),
        "candidates": int(os.getenv("TOP_CANDIDATES_FUSED", 20)),
        "rrf_k": int(os.getenv("RRF_K", 10)),
        "rrf_dense_weight": float(os.getenv("RRF_DENSE_WEIGHT", 0.6)),
        "rrf_sparse_weight": float(os.getenv("RRF_SPARSE_WEIGHT", 0.4)),
        "graph_search": graph_search_enabled(),
        "rrf_graph_weight": float(os.getenv("RRF_GRAPH_WEIGHT", 0.8)),
        "relevance_threshold": float(os.getenv("RELEVANCE_THRESHOLD", 0.60)),
        "faithfulness_threshold": 0.80,
        "llm_model": llm.model_name(),
        "max_upload_mb": MAX_UPLOAD_MB,
        "public_demo": demo.ENABLED,
    }


def _save_upload(file: UploadFile) -> Path:
    """
    Copies an upload into its own temp directory, enforcing the size limit.
    Only the base name is kept, so a crafted filename cannot escape the directory.
    """
    filename = Path((file.filename or "").replace("\\", "/")).name
    validate_document_file(filename)

    temp_dir = Path(tempfile.mkdtemp(prefix="enterprise_rag_"))
    path = temp_dir / filename
    limit = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with open(path, "wb") as out:
            while block := file.file.read(1024 * 1024):
                written += len(block)
                if written > limit:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File is larger than the {MAX_UPLOAD_MB} MB limit.",
                    )
                out.write(block)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return path


async def _run_ingest(path: Path, tenant_id: str, timer: StageTimer) -> IngestResponse:
    """
    Indexes a saved upload, then deletes it. Parsing, embedding and index writes run
    on worker threads so the event loop stays free for other requests.
    """
    filename = path.name
    file_type = path.suffix.lower().lstrip(".")

    try:
        with timer.stage("hash") as detail:
            content_hash = await run_in_threadpool(compute_file_sha256, path)
            detail["sha256"] = content_hash

        async with async_session_factory() as session:
            with timer.stage("duplicate_check") as detail:
                decision = await evaluate_ingestion_action(
                    session=session,
                    filename=filename,
                    content_hash=content_hash,
                    tenant_id=tenant_id,
                )
                detail.update(action=decision.action.value, version=decision.target_version)

                # A known document may lack a summary, or have only an outline from before a key was set
                known = decision.action == IngestionAction.SKIP
                # The same content may arrive under another name; index it under the recorded one
                indexed_name = (
                    (await session.get(Document, decision.existing_document_id)).filename
                    if known else filename
                )
                old_summary = await session.scalar(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == decision.existing_document_id,
                        DocumentChunk.parent_id.endswith("_sum", autoescape=True),
                    )
                ) if known else None
                kind = (old_summary.chunk_metadata or {}).get("summary") if old_summary else None
                needs_summary = kind is None or (kind == "outline" and get_summarizer().uses_llm)
                detail["summary_only"] = known and needs_summary

            if known and not needs_summary:
                return IngestResponse(
                    status="SKIPPED",
                    filename=filename,
                    content_hash=content_hash,
                    file_type=file_type,
                    tenant_id=tenant_id,
                    version=decision.target_version,
                    total_chunks=0,
                    message="Identical document hash already indexed for this tenant. Skipped re-indexing.",
                )

            with timer.stage("parse") as detail:
                parsed_doc = await run_in_threadpool(
                    get_parser().parse_file,
                    path,
                    tenant_id=tenant_id,
                    version=decision.target_version,
                )
                parsed_doc.filename = indexed_name
                detail["sections"] = [s.title for s in parsed_doc.sections[:8]]
                detail["count"] = len(parsed_doc.sections)

            with timer.stage("summarize") as detail:
                summary = await run_in_threadpool(get_summarizer().summarize, parsed_doc)
                detail["text"] = summary.parent_text
                detail["kind"] = summary.metadata["summary"]

            with timer.stage("chunk") as detail:
                chunks = [] if known else await run_in_threadpool(
                    get_chunker().chunk_document, parsed_doc
                )
                chunks.append(summary)
                detail["children"] = len(chunks)
                detail["parents"] = len({c.parent_id for c in chunks})
                if demo.ENABLED and len(chunks) > demo.MAX_CHUNKS_PER_DOCUMENT:
                    raise HTTPException(413, "This document is too long for the public demo. Try a shorter one.")

            if _hybrid_retriever is None:
                timer.emit({"type": "loading"})
            retriever = await run_in_threadpool(get_hybrid_retriever)

            with timer.stage("dense_index") as detail:
                detail["count"] = await run_in_threadpool(
                    retriever.dense_retriever.index_chunks, chunks
                )
            with timer.stage("bm25_index") as detail:
                detail["count"] = await run_in_threadpool(
                    retriever.sparse_retriever.index_chunks, chunks
                )

            with timer.stage("persist") as detail:
                if known:
                    document_id = decision.existing_document_id
                    if old_summary:
                        await session.delete(old_summary)
                else:
                    doc_record = Document(
                        filename=filename,
                        content_hash=content_hash,
                        file_type=parsed_doc.file_type,
                        version=decision.target_version,
                        tenant_id=tenant_id,
                    )
                    session.add(doc_record)
                    await session.flush()
                    document_id = doc_record.id

                session.add_all([
                    DocumentChunk(
                        document_id=document_id,
                        chunk_index=c.chunk_index,
                        parent_id=c.parent_id,
                        child_text=c.child_text,
                        parent_text=c.parent_text,
                        token_count=c.token_count,
                        chunk_metadata=c.metadata,
                    )
                    for c in chunks
                ])
                await session.commit()
                detail["rows"] = len(chunks) + (0 if known else 1)

            if known:
                return IngestResponse(
                    status="SUMMARIZED",
                    filename=filename,
                    content_hash=content_hash,
                    file_type=parsed_doc.file_type,
                    tenant_id=tenant_id,
                    version=decision.target_version,
                    total_chunks=1,
                    message="Document was already indexed. Its summary has been added or updated.",
                )

            return IngestResponse(
                status="INDEXED" if decision.action == IngestionAction.INDEX_NEW else "UPDATED",
                filename=filename,
                content_hash=content_hash,
                file_type=parsed_doc.file_type,
                tenant_id=tenant_id,
                version=decision.target_version,
                total_chunks=len(chunks),
                message=f"Document successfully indexed into Qdrant & BM25 with {len(chunks)} chunks.",
            )
    finally:
        shutil.rmtree(path.parent, ignore_errors=True)


async def _check_demo_space(filename: str, tenant_id: str) -> None:
    """Public demo only: caps documents per workspace and overall."""
    if not demo.ENABLED:
        return
    async with async_session_factory() as session:
        names = set(await session.scalars(
            select(Document.filename).where(Document.tenant_id == tenant_id)
        ))
        total = await session.scalar(select(func.count(Document.id)))
    if filename not in names and len(names) >= demo.MAX_DOCUMENTS_PER_WORKSPACE:
        raise HTTPException(409, f"The demo allows {demo.MAX_DOCUMENTS_PER_WORKSPACE} documents each. Remove one first.")
    if total >= demo.MAX_DOCUMENTS_TOTAL:
        raise HTTPException(503, "The demo is full right now. Documents are cleared daily, so try again later.")


async def _receive_upload(file: UploadFile, tenant_id: str) -> Path:
    path = await run_in_threadpool(_save_upload, file)
    try:
        await _check_demo_space(path.name, tenant_id)
    except BaseException:
        shutil.rmtree(path.parent, ignore_errors=True)
        raise
    return path


# Shared by both ingest routes, so using one does not reset the other
_limit_ingest = Depends(demo.limit(6, 600))
_limit_ask = Depends(demo.limit(10, 60))
# Public demo: one document is indexed at a time
_ingest_slot = asyncio.Semaphore(1 if demo.ENABLED else 100)


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED, dependencies=[_limit_ingest])
async def ingest_document(
    file: UploadFile = File(..., description="Document file to index (PDF, MD, TXT)"),
    tenant_id: str = Form("default", description="Tenant isolation identifier"),
    version: int = Form(1, description="Ignored: the version is assigned automatically"),
):
    """
    Multi-format document ingestion pipeline: SHA-256 fingerprint, duplicate check,
    parsing, parent-child chunking, dual indexing (Qdrant + BM25), PostgreSQL metadata.
    The document version is assigned automatically.
    """
    path = await _receive_upload(file, tenant_id)
    async with _ingest_slot:
        return await _run_ingest(path, tenant_id, StageTimer())


# Keeps running ingestions referenced, so they finish even if the browser disconnects
_ingest_tasks: set = set()


@router.post("/ingest/stream", dependencies=[_limit_ingest])
async def ingest_document_stream(
    file: UploadFile = File(..., description="Document file to index (PDF, MD, TXT)"),
    tenant_id: str = Form("default", description="Tenant isolation identifier"),
):
    """Same as /ingest, streaming one JSON event per line as each stage starts and ends."""
    path = await _receive_upload(file, tenant_id)
    events: asyncio.Queue = asyncio.Queue()

    async def work():
        try:
            async with _ingest_slot:
                result = await _run_ingest(path, tenant_id, StageTimer(on_event=events.put_nowait))
            events.put_nowait({"type": "result", "data": result.model_dump(mode="json")})
        except HTTPException as e:
            events.put_nowait({"type": "error", "detail": e.detail})
        except Exception:
            logger.exception("Streaming ingestion failed")
            events.put_nowait({"type": "error"})
        finally:
            events.put_nowait(None)

    task = asyncio.create_task(work())
    _ingest_tasks.add(task)
    task.add_done_callback(_ingest_tasks.discard)

    async def stream():
        while (event := await events.get()) is not None:
            yield json.dumps(event) + "\n"

    return _ndjson(stream())


@router.get("/documents", response_model=List[DocumentInfo])
async def list_documents(tenant_id: str = "default"):
    """Documents in a workspace, by name."""
    async with async_session_factory() as session:
        rows = await session.execute(
            select(
                Document.filename,
                func.max(Document.version),
                func.count(DocumentChunk.id),
            )
            .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
            .where(Document.tenant_id == tenant_id)
            .group_by(Document.filename)
            .order_by(Document.filename)
        )
        return [DocumentInfo(filename=f, version=v, chunks=c) for f, v, c in rows]


@router.delete("/documents", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(demo.limit(20, 60))])
async def remove_document(filename: str, tenant_id: str = "default"):
    """
    Removes a document and all its versions from Qdrant, BM25 and PostgreSQL.
    The PostgreSQL record goes last: if an index fails, the document stays listed
    and removing it again finishes the job.
    """
    async with async_session_factory() as session:
        match = (Document.filename == filename, Document.tenant_id == tenant_id)
        if not await session.scalar(select(Document.id).where(*match).limit(1)):
            raise HTTPException(status_code=404, detail=f"{filename} is not in this workspace.")
        try:
            retriever = await run_in_threadpool(get_hybrid_retriever)
            await run_in_threadpool(retriever.dense_retriever.remove_document, filename, tenant_id)
            await run_in_threadpool(retriever.sparse_retriever.remove_document, filename, tenant_id)
            await session.execute(delete(Document).where(*match))  # chunks and jobs cascade
            await session.commit()
        except Exception:
            logger.exception("Removing a document failed")
            raise HTTPException(
                status_code=503,
                detail=f"Could not finish removing {filename}. Check that Qdrant and PostgreSQL are running, then remove it again.",
            )


async def remove_expired_documents() -> None:
    """Public demo only: clears documents added more than a day ago."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=demo.EXPIRE_HOURS)
    async with async_session_factory() as session:
        expired = (await session.execute(
            select(Document.filename, Document.tenant_id)
            .group_by(Document.filename, Document.tenant_id)
            .having(func.max(Document.created_at) < cutoff)
        )).all()
    for filename, tenant_id in expired:
        try:
            await remove_document(filename, tenant_id)
        except HTTPException as e:
            logger.warning("Could not clear an expired document: %s", e.detail)


async def demo_upkeep() -> None:
    """Loads the models before the first visitor arrives, then clears old documents every hour."""
    while True:
        try:
            await run_in_threadpool(get_hybrid_retriever)
            await remove_expired_documents()
        except Exception:
            logger.exception("Demo upkeep failed")
        await asyncio.sleep(3600)


def _ndjson(content) -> StreamingResponse:
    return StreamingResponse(
        content,
        media_type="application/x-ndjson",
        # Stops proxies from buffering the stream
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _run_ask(request: AskRequest, timer: StageTimer) -> GuardedRAGResponse:
    with demo.question_slot():
        return _answer(request, timer)


def _answer(request: AskRequest, timer: StageTimer) -> GuardedRAGResponse:
    """Retrieval, context expansion, generation and verification for one question."""
    if _hybrid_retriever is None:
        timer.emit({"type": "loading"})
    retriever = get_hybrid_retriever()

    # 1. Retrieve & Rerank (tracks dense, bm25, rrf, and rerank)
    retrieved_chunks = retriever.retrieve(
        query=request.query,
        tenant_id=request.tenant_id,
        top_k=request.top_k,
        timer=timer,
    )

    # 2. Reconstruct Parent Context
    with timer.stage("context_expansion") as detail:
        context = get_context_reconstructor().reconstruct(retrieved_chunks)
        detail["words"] = context.total_words
        detail["blocks"] = [
            {"citation_id": b.citation_id, "section": b.section_title, "filename": b.filename}
            for b in context.blocks
        ]

    # 3. Generate Grounded Answer
    with timer.stage("generation") as detail:
        grounded_answer = get_generator().generate(query=request.query, context=context)
        detail["tokens"] = grounded_answer.token_usage.get("total_tokens", 0)
        detail["model"] = grounded_answer.model_name if grounded_answer.from_llm else None

    # 4. Apply Quality Guardrail & Claim-Level Verification
    with timer.stage("verification") as detail:
        guardrail = get_guardrail()
        response = guardrail.evaluate(
            query=request.query,
            grounded_answer=grounded_answer,
            context=context,
        )
        detail["status"] = response.status.value
        detail["reason"] = response.abstention_reason
        detail["low_relevance"] = bool(
            context.blocks and context.blocks[0].highest_score < guardrail.retrieval_threshold
        )
        report = response.verification_report
        detail["claims"] = [
            {"text": c.claim_text, "status": c.status.value, "score": c.entailment_score}
            for c in (report.claims if report else [])
        ]

    # 5. Attach telemetry latency profile
    response.latency_ms = timer.get_summary().to_dict()
    return response


@router.post("/ask", response_model=GuardedRAGResponse, dependencies=[_limit_ask])
def ask_question(request: AskRequest):
    """
    End-to-End Enterprise RAG Pipeline:
    1. Hybrid Retrieval (Qdrant Dense + BM25 Sparse + RRF)
    2. Cross-Encoder Precision Reranking (bge-reranker-base)
    3. Hierarchical Context Reconstruction & Deduplication
    4. Grounded Generation with mandatory bracket citations [1], [2]
    5. Quality Guardrail: abstention thresholds and claim-level audit
    """
    return _run_ask(request, StageTimer())


@router.post("/ask/stream", dependencies=[_limit_ask])
def ask_question_stream(request: AskRequest):
    """Same as /ask, streaming one JSON event per line as each stage starts and ends."""
    events: queue.Queue = queue.Queue()

    def work():
        try:
            response = _run_ask(request, StageTimer(on_event=events.put))
            events.put({"type": "result", "data": response.model_dump(mode="json")})
        except HTTPException as e:
            events.put({"type": "error", "detail": e.detail})
        except Exception:
            logger.exception("Streaming question failed")
            events.put({"type": "error"})
        finally:
            events.put(None)

    def stream():
        threading.Thread(target=work, daemon=True).start()
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    return _ndjson(stream())
