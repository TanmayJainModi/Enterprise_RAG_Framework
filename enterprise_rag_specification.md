# Enterprise Hybrid RAG & Retrieval Intelligence Platform
## Comprehensive Architectural Specification, System Design & Implementation Roadmap

---

## 0. Quick-Start Engineering Roadmap (Phase & Task Plan)

> **Execution Tracker**: Step-by-step implementation plan and deterministic milestones across all 5 phases.

### Phase 1: Ingestion Pipeline & Dual-Index Storage Engine
**Goal:** Ingest multi-format documents, prevent duplicate re-indexing via hashing, and synchronize chunks across dense (Qdrant) and sparse (BM25) stores.
* **Task 1.1: Project Scaffolding & Container Infrastructure**
  * Set up project directory structure, dependencies (`pyproject.toml` / `requirements.txt`).
  * Configure `docker-compose.yml` with **Qdrant** (`:6333`) and **PostgreSQL** (`:5432`).
  * Initialize PostgreSQL schema (`documents`, `document_chunks`, `ingestion_jobs`).
* **Task 1.2: Multi-Format Document Parsers**
  * Implement `DocumentParser` supporting Markdown, Plain Text, and PDF (via `pymupdf`).
  * Extract structural metadata: file name, section headers, document version, tenant ID.
* **Task 1.3: Content Hashing & Incremental Ingestion Engine**
  * Implement `hasher.py`: Compute `SHA-256` of incoming raw document content.
  * Check PostgreSQL registry: If hash exists, skip re-indexing. If document updated, soft-delete prior chunks and trigger re-indexing.
* **Task 1.4: Dual Indexing (Qdrant Dense + BM25 Sparse)**
  * Implement `EmbeddingService` using `BAAI/bge-small-en-v1.5` or `text-embedding-3-small`.
  * Create Qdrant collection with cosine distance and payload schema.
  * In parallel, build an inverted BM25 index over the identical tokenized text corpus (`rank-bm25`).
* 🎯 **Milestone 1 Verification**: Run `test_ingestion.py`. Ingest 3 sample docs; verify that Qdrant vector count matches BM25 token corpus count exactly, and uploading identical docs skips re-indexing.

---

### Phase 2: Two-Stage Hybrid Retrieval & Cross-Encoder Reranking
**Goal:** Deliver high recall across semantic queries and technical keywords, then prune noisy candidates via cross-attention reranking.
* **Task 2.1: Dense Vector Retrieval with Payload Filters**
  * Implement `DenseRetriever`: Embed user query and perform k-NN search in Qdrant.
  * Support Qdrant payload filters (e.g., `tenant_id`, `doc_type`, `version`).
* **Task 2.2: Sparse BM25 Keyword Search**
  * Implement `SparseRetriever`: Tokenize query and score across BM25 inverted index.
  * Catches out-of-vocabulary terms, error codes (`ERR_401`), and exact API signatures.
* **Task 2.3: Reciprocal Rank Fusion (RRF) Layer**
  * Implement `ReciprocalRankFusion`: Merge top-20 dense and top-20 sparse results using positional rank:
    $$\text{RRF Score}(d) = \frac{0.7}{60 + \text{Dense\_Rank}(d)} + \frac{0.3}{60 + \text{Sparse\_Rank}(d)}$$
  * Output a single fused pool of Top-20 candidate chunks.
* **Task 2.4: Cross-Encoder Reranking Layer**
  * Integrate `BAAI/bge-reranker-base` via `sentence-transformers`.
  * Pass query-document pairs `(query, candidate_document)` through joint cross-attention.
  * Score and prune the fused Top-20 down to the Top-5 highest precision chunks.
* 🎯 **Milestone 2 Verification**: Run `test_hybrid_retrieval.py`. Validate that exact keyword queries and semantic queries both place relevant documents in the Top-3.

---

### Phase 3: Hierarchical Chunking & Grounded Generation
**Goal:** Eliminate sliced-context hallucinations by searching on child vectors but generating from expanded parent sections with strict inline citations.
* **Task 3.1: Hierarchical Parent-Child Chunking**
  * Build chunking engine: Document $\rightarrow$ Parent Sections (~800 tokens) $\rightarrow$ Child Chunks (~150 tokens).
  * Child chunks are vectorized in Qdrant with `payload={"parent_id": ..., "parent_text": ...}`.
* **Task 3.2: Parent Context Reconstruction & Deduplication**
  * When a child chunk is selected by the reranker, pull its parent section.
  * Deduplicate/merge overlapping parent sections so context window tokens are not wasted.
  * Format context into numbered blocks `[1]`, `[2]`, `[3]` with source metadata.
* **Task 3.3: Grounded Generation Prompt & Citation Contracts**
  * Design system prompt enforcing strict adherence to context and bracketed citations: `"According to [1], ..."`
  * Instruct model to explicitly state when context is insufficient rather than assuming facts.
* **Task 3.4: Structured Output Serialization**
  * Define Pydantic response models returning `{ answer, citations: [...], retrieval_metadata: {...} }`.
* 🎯 **Milestone 3 Verification**: Run `test_generation.py`. Ensure every answer includes bracketed references and source metadata maps cleanly to cited text.

---

### Phase 4: Claim-Level Citation Verification & Calibrated Abstention
**Goal:** Verify that citations actually support the statements made, and deterministically abstain when evidence is weak.
* **Task 4.1: Atomic Claim Extractor**
  * Build parser/prompt that extracts distinct factual assertions from the generated answer.
* **Task 4.2: Entailment Verification Engine**
  * Build LLM-as-judge entailment evaluator: Classify whether each chunk logically entails the claim (`SUPPORTED` vs `UNSUPPORTED`).
* **Task 4.3: Calibrated Abstention Gate**
  * Dual-check gate:
    1. **Retrieval Gate**: Top reranker score below threshold (e.g., score $< 0.60$).
    2. **Verification Gate**: Any high-salience claim classified as `UNSUPPORTED`.
  * On failure, bypass answer delivery and return structured abstention (`{"status": "ABSTAIN", "suggested_documents": [...]}`).
* **Task 4.4: FastAPI Application & Endpoints**
  * Implement `POST /v1/ingest`, `POST /v1/ask`, and `GET /v1/health`.
* 🎯 **Milestone 4 Verification**: Run `test_verification.py`. Provide deliberately unanswerable queries; verify 100% trigger structured abstention.

---

### Phase 5: Evaluation Harness, Benchmarking & Production Packaging
**Goal:** Provide empirical proof of system quality through a golden test benchmark, latency tracing, and containerized deployment.
* **Task 5.1: Golden Evaluation Dataset Assembly**
  * Curate 50–75 test questions across: Keyword-heavy, Semantic, Multi-hop, and Unanswerable.
* **Task 5.2: Retrieval Evaluation Engine (`evals/retrieval_eval.py`)**
  * Measure **Recall@K**, **Precision@K**, **MRR**, and **nDCG** across Dense-only vs. BM25-only vs. Hybrid vs. Hybrid + Reranker.
* **Task 5.3: Generation Evaluation Engine (`evals/generation_eval.py`)**
  * Benchmark end-to-end answers using **Ragas**: Faithfulness, Answer Relevance, Citation Recall.
* **Task 5.4: OpenTelemetry Tracing & Stage Latency Tracking**
  * Instrument each stage (`dense_ms`, `bm25_ms`, `rrf_ms`, `rerank_ms`, `llm_ms`, `verification_ms`).
* **Task 5.5: Dockerization & Production Documentation**
  * Finalize `Dockerfile` and `docker-compose.yml` for single-command deployment.
* 🎯 **Milestone 5 Verification**: Run `python evals/retrieval_eval.py` and `python evals/generation_eval.py`. Generate benchmark comparison tables and verify all Docker containers start cleanly.

---

## 1. Executive Summary

### 1.1 Project Title
**Enterprise Hybrid RAG & Retrieval Intelligence Platform**

### 1.2 System Positioning
Most enterprise AI projects fail in production because they treat Retrieval-Augmented Generation (RAG) as a simple database query: *"embed a PDF into a vector store and pass the top results to an LLM."* In real enterprise workloads, this naive approach collapses under technical vocabulary, splits critical context across arbitrary token boundaries, injects irrelevant noise into the prompt, and hallucinates citations.

This project delivers a **production-grade enterprise knowledge retrieval and grounding platform**. It reframes RAG as a multi-stage information retrieval, reranking, verification, and evaluation pipeline:
1. **Dual-Index Hybrid Retrieval (Dense Vector + Sparse Lexical)** fused via **Reciprocal Rank Fusion (RRF)**.
2. **Two-Stage Re-ranking** using a Cross-Encoder to eliminate false positives and solve the "lost in the middle" attention failure.
3. **Hierarchical Parent-Child Indexing** (small chunks for vector precision, expanded parent sections for generative context).
4. **Claim-Level Citation Verification & Calibrated Abstention** to deterministically eliminate hallucinations and ungrounded claims.
5. **Quantitative Evaluation Harness** measuring retrieval metrics (Recall@K, MRR, nDCG) separately from generation metrics (Faithfulness, Context Precision, Citation Recall).

---

## 2. Problem Statement: The 5 Failure Modes of Naive RAG

| # | Naive RAG Failure Mode | Real-World Impact | How Naive RAG Breaks |
| :--- | :--- | :--- | :--- |
| **1** | **Lexical Blindness (Vector-Only Retrieval)** | Exact product IDs, error codes (`ERR_AUTH_409`), SQL queries, or function names (`on_payment_failed`) are missed. | Vector embeddings compress semantics into continuous space; rare alphanumeric tokens and exact keywords blur together, yielding poor cosine similarity for specific identifiers. |
| **2** | **"Lost in the Middle" & Context Noise** | Passing top-15 vector chunks directly into prompt wastes tokens, exceeds rate limits, and causes LLM attention degradation. | Bi-encoder vector search produces high recall but low precision. LLMs pay attention primarily to the start and end of prompt context, ignoring critical facts placed in the middle. |
| **3** | **Chunk Boundary Fragmentation** | Sentences, code blocks, or structured tables get sliced in half across arbitrary 500-token boundaries. | Small chunks provide high vector match precision but lack surrounding context. Large chunks dilute vector embeddings with multi-topic noise. |
| **4** | **Hallucinated & Unsupported Citations** | The model outputs `"According to [1], refund window is 60 days"`, but Document `[1]` says 30 days or mentions nothing about refunds. | Standard prompts cannot guarantee that generated sentences logically follow from referenced citations. |
| **5** | **Overconfident Guessing (No Abstention)** | When the internal documents do not contain the answer, the LLM hallucinates plausible-sounding fiction. | Systems fail to measure retrieval confidence and lack an explicit, calibrated mechanism to say *"I don't have sufficient evidence in indexed documents to answer this reliably."* |

---

## 3. Our Solution: The Retrieval Intelligence Architecture

### 3.1 High-Level Architecture Flowchart

```
┌────────────────────────────────────────────────────────────────────────┐
│                        ENTERPRISE DOCUMENT CORPUS                      │
│                   (Markdown, PDF, HTML, Plain Text)                    │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     DOCUMENT INGESTION & PIPELINE                      │
│    • SHA-256 Content Hashing (Incremental Indexing / Deduplication)    │
│    • Structural Cleaning & Metadata Extraction (Version, RBAC, Source) │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      HIERARCHICAL CHUNKING ENGINE                      │
│    • Parent Blocks: Section/Document Structure (~800 tokens)           │
│    • Child Chunks: Granular Sentences/Paragraphs (~150 tokens)         │
└───────────────────┬────────────────────────────────┬───────────────────┘
                    │                                │
                    ▼                                ▼
       ┌────────────────────────┐       ┌────────────────────────┐
       │ DENSE VECTOR PIPELINE  │       │ SPARSE SEARCH PIPELINE │
       │ • BGE / OpenAI Embed   │       │ • Inverted Index       │
       │ • Qdrant Vector DB     │       │ • BM25 Lexical Scoring │
       └────────────┬───────────┘       └────────────┬───────────┘
                    │                                │
                    │ Top-20 Dense Chunks            │ Top-20 BM25 Chunks
                    └───────────────┬────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                 RECIPROCAL RANK FUSION (RRF) ENGINE                    │
│           Score(d) = Σ [ w_m / (k + rank_m(d)) ]  (Top-20 Fused)       │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   CROSS-ENCODER RERANKING LAYER                        │
│      • Model: BAAI/bge-reranker-base (Joint Query-Document Attention)  │
│      • Prunes Fused Top-20 down to Top-5 High-Precision Candidates     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                 PARENT-CHILD CONTEXT RECONSTRUCTION                    │
│    • Replaces Child Chunks with surrounding Parent Section Context     │
│    • Deduplicates overlapping sections & formats numbered blocks [1..5]│
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   STRUCTURED GENERATION WITH CITATIONS                 │
│    • LLM Prompt enforcing strict inline citations: "According to [1].."│
│    • Structured Output: { answer, citations: [...], context_used }    │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│             CLAIM-LEVEL CITATION VERIFIER & ABSTENTION GATE            │
│    • Claim Extraction: Parse answer into discrete factual claims       │
│    • Entailment Check: LLM-judge verifies Claim ↔ Cited Chunk support  │
│    • Confidence Threshold: Calibrated cutoff for answer vs. abstention │
└───────────────────┬────────────────────────────────┬───────────────────┘
                    │                                │
            [All Supported]                 [Low Confidence / Fail]
                    │                                │
                    ▼                                ▼
       ┌────────────────────────┐       ┌────────────────────────┐
       │ RETURN GROUNDED ANSWER │       │  RETURN ABSTAIN STATUS │
       │ • Verified Citations   │       │ • Insufficient evidence│
       │ • Latency & Cost Trace │       │ • Suggested search docs│
       └────────────────────────┘       └────────────────────────┘
```

---

## 4. Deep-Dive Component Specifications

### 4.1 Ingestion & Hierarchical Chunking
* **SHA-256 Deduplication**: Documents are hashed before processing. If a document hash already exists in PostgreSQL, re-indexing is skipped. If modified, the prior version is invalidated and re-indexed.
* **Parent-Child Strategy**:
  * **Child Chunks (150 tokens)**: Embedded into vector space for fine-grained cosine similarity lookups. Contains metadata: `{ chunk_id, parent_id, document_id, section_title }`.
  * **Parent Chunks (800 tokens)**: Markdown sections containing the full context, code blocks, or tables. Kept in PostgreSQL/Qdrant payload.
  * **Benefit**: Vector search matches on precise sentences, but the generative model receives the full surrounding paragraph, eliminating sliced-context hallucinations.

### 4.2 Dual-Index Hybrid Retrieval & RRF Fusion
* **Dense Pipeline**: Embeds query and computes cosine similarity against Qdrant collection using HNSW indexing.
* **Sparse Pipeline**: Tokenizes query into exact keywords, computing BM25 relevance scores over the corpus.
* **Reciprocal Rank Fusion (RRF)**: Merges disparate score scales (cosine 0 to 1 vs. unbound BM25 scores) using positional rank:
  ```text
  RRF Score(document) = [0.7 / (60 + Dense_Rank(document))] + [0.3 / (60 + Sparse_Rank(document))]
  ```
  This guarantees that documents ranking high on either semantic similarity or exact keyword matching appear at the top of the fused 20-candidate pool.

### 4.3 Cross-Encoder Re-Ranking
* **Bi-Encoder vs. Cross-Encoder**: Bi-encoders compute independent embeddings E(query) and E(document). Cross-encoders (`bge-reranker-base`) process query and document together through joint cross-attention transformer layers.
* **Impact**: Prunes the fused Top-20 down to the Top-5 most relevant passages, cutting prompt tokens by ~45% and eliminating noisy, distractor passages.

### 4.4 Claim-Level Citation Verification & Calibrated Abstention
* **Claim Extraction**: The generated response is parsed into distinct factual claims.
* **Entailment Verification**: An LLM-as-judge classifies whether each claim is:
  * `SUPPORTED`: Explicitly stated or logically entailed by cited chunk.
  * `UNSUPPORTED`: Not stated, contradictory, or fabricated.
* **Abstention Gate**: If the top reranker score is below threshold (relevance score < 0.60) or unsupported claims cannot be reconciled, the system returns:
  ```json
  {
    "status": "ABSTAIN",
    "answer": "I do not have sufficient verified evidence in the indexed documentation to answer this question.",
    "confidence_score": 0.42,
    "suggested_documents": ["billing_faq.md", "enterprise_sla.pdf"]
  }
  ```

---

## 5. Technology Stack & Architectural Rationale

| Layer | Technology | Engineering Rationale |
| :--- | :--- | :--- |
| **Language & Runtime** | **Python 3.11+ / AsyncIO** | Ecosystem standard for modern LLM and data retrieval pipelines. |
| **API Framework** | **FastAPI** | High-throughput asynchronous routing, Pydantic v2 data validation, native OpenAPI docs. |
| **Vector Database** | **Qdrant (Docker)** | Native support for dense + sparse vectors, payload filtering during HNSW traversal (RBAC/tenant isolation), Rust performance. |
| **Sparse Lexical Search** | **BM25 (`rank-bm25`)** | Deterministic keyword inverted indexing for exact code symbols, product IDs, and API error codes. |
| **Dense Embeddings** | **BAAI/bge-small-en-v1.5** / **text-embedding-3-small** | High MTEB retrieval performance at compact dimensional footprints (384-dim / 1536-dim). |
| **Cross-Encoder Reranker** | **BAAI/bge-reranker-base** | Fast token-to-token cross-attention reranking running locally in sub-50ms. |
| **Relational Metadata** | **PostgreSQL** | Source document registry, ingestion audit trail, document versions, evaluation history. |
| **Evaluation Suite** | **Ragas & Custom Eval Harness** | Automated measurement of Recall@K, MRR, nDCG, Faithfulness, and Answer Relevance against golden datasets. |
| **Observability** | **OpenTelemetry & Prometheus** | Distributed tracing across retrieval stages (dense time, BM25 time, fusion time, rerank time, LLM latency). |
| **Containerization** | **Docker & Docker Compose** | Reproducible deployment of FastAPI app, Qdrant engine, and PostgreSQL database. |

---

## 6. Naive RAG vs. Enterprise Hybrid RAG

| Capability | Naive RAG (Student / Tutorial) | Our Enterprise Hybrid RAG Platform |
| :--- | :--- | :--- |
| **Retrieval Strategy** | Dense vector search only (Chroma/FAISS) | **Two-Stage Hybrid Search**: Dense Vectors + Sparse BM25 via RRF |
| **Exact Term Precision** | Fails on error codes, function names, SKUs | **High Recall on Technical Keywords & Code Identifiers** |
| **Context Quality** | Top-15 uncurated chunks dumped into prompt | **Cross-Encoder Reranking** (Prunes top-20 to top-5) |
| **Chunking** | Naive fixed 500-token chunks | **Hierarchical Parent-Child** (Small search vectors, rich parent context) |
| **Citation Integrity** | Unchecked model citations | **Automated Claim-Level Entailment Verification** |
| **Unknown Questions** | Hallucinates plausible-sounding fiction | **Calibrated Abstention** with structured fallback suggestions |
| **Quality Evaluation** | "Eyeballing" answers in a chatbot UI | **Automated Golden Dataset Benchmarking** (MRR, nDCG, Faithfulness) |
| **Enterprise Isolation** | Global search across all documents | **Payload Pre-Filtering** in Qdrant (Tenant ID, Document Version, RBAC) |

---

## 7. Phase-Wise & Task-Wise Engineering Roadmap

The project is structured into **5 sequential phases**, each composed of discrete, testable tasks. Every phase concludes with a deterministic milestone verification test.

---

### Phase 1: Ingestion Pipeline & Dual-Index Storage Engine
**Goal:** Ingest multi-format documents, prevent duplicate re-indexing via hashing, and synchronize chunks across dense (Qdrant) and sparse (BM25) stores.

* **Task 1.1: Project Scaffolding & Container Infrastructure**
  * Set up project directory structure, dependencies (`pyproject.toml` / `requirements.txt`).
  * Configure `docker-compose.yml` with **Qdrant** (`:6333`) and **PostgreSQL** (`:5432`).
  * Initialize PostgreSQL schema (`documents`, `document_chunks`, `ingestion_jobs`).
* **Task 1.2: Multi-Format Document Parsers**
  * Implement `DocumentParser` supporting Markdown, Plain Text, and PDF (via `pymupdf`).
  * Extract structural metadata: file name, section headers, document version, tenant ID.
* **Task 1.3: Content Hashing & Incremental Ingestion Engine**
  * Implement `hasher.py`: Compute `SHA-256` of incoming raw document content.
  * Check PostgreSQL registry: If hash exists, skip re-indexing. If document updated, soft-delete prior chunks and trigger re-indexing.
* **Task 1.4: Dual Indexing (Qdrant Dense + BM25 Sparse)**
  * Implement `EmbeddingService` using `BAAI/bge-small-en-v1.5` or `text-embedding-3-small`.
  * Create Qdrant collection with cosine distance and payload schema.
  * In parallel, build an inverted BM25 index over the identical tokenized text corpus (`rank-bm25`).
* **Milestone 1 Verification**: Run ingestion test script (`test_ingestion.py`). Ingest 3 sample docs; verify that Qdrant vector count matches BM25 token corpus count exactly, and uploading identical docs skips re-indexing.

---

### Phase 2: Two-Stage Hybrid Retrieval & Cross-Encoder Reranking
**Goal:** Deliver high recall across semantic queries and technical keywords, then prune noisy candidates via cross-attention reranking.

* **Task 2.1: Dense Vector Retrieval with Payload Filters**
  * Implement `DenseRetriever`: Embed user query and perform k-NN search in Qdrant.
  * Support Qdrant payload filters (e.g., `tenant_id`, `doc_type`, `version`).
* **Task 2.2: Sparse BM25 Keyword Search**
  * Implement `SparseRetriever`: Tokenize query and score across BM25 inverted index.
  * Catches out-of-vocabulary terms, error codes (`ERR_401`), and exact API signatures.
* **Task 2.3: Reciprocal Rank Fusion (RRF) Layer**
  * Implement `ReciprocalRankFusion`: Merge top-20 dense and top-20 sparse results using rank-based weighting:
    ```text
    RRF Score(document) = [0.7 / (60 + Dense_Rank(document))] + [0.3 / (60 + Sparse_Rank(document))]
    ```
  * Output a single fused pool of Top-20 candidate chunks.
* **Task 2.4: Cross-Encoder Reranking Layer**
  * Integrate `BAAI/bge-reranker-base` via `sentence-transformers`.
  * Pass query-document pairs (query, candidate_document) through joint cross-attention.
  * Score and prune the fused Top-20 down to the Top-5 highest precision chunks.
* **Milestone 2 Verification**: Run retrieval benchmark script (`test_hybrid_retrieval.py`). Validate that exact keyword queries and semantic queries both place relevant documents in the Top-3.
* **Milestone 2 Verification**: Run retrieval benchmark script (`test_hybrid_retrieval.py`). Validate that exact keyword queries and semantic queries both place relevant documents in the Top-3.

---

### Phase 3: Hierarchical Chunking & Grounded Generation
**Goal:** Eliminate sliced-context hallucinations by searching on child vectors but generating from expanded parent sections with strict inline citations.

* **Task 3.1: Hierarchical Parent-Child Chunking**
  * Build chunking engine: Document -> Parent Sections (~800 tokens) -> Child Chunks (~150 tokens).
  * Child chunks are vectorized in Qdrant with `payload={"parent_id": ..., "parent_text": ...}`.
* **Task 3.2: Parent Context Reconstruction & Deduplication**
  * When a child chunk is selected by the reranker, pull its parent section.
  * If multiple top chunks share the same parent section, merge/deduplicate them so context window tokens are not wasted.
  * Format context into numbered blocks `[1]`, `[2]`, `[3]` with source metadata.
* **Task 3.3: Grounded Generation Prompt & Citation Contracts**
  * Design system prompt enforcing strict adherence to context and bracketed citations: `"According to [1], ..."`
  * Instruct model to explicitly state when context is insufficient rather than assuming facts.
* **Task 3.4: Structured Output Serialization**
  * Define Pydantic response models:
    ```json
    {
      "answer": "...",
      "citations": [
        { "citation_id": 1, "source_doc": "auth.md", "section": "OAuth Flow", "chunk_id": "c_42" }
      ],
      "retrieval_metadata": { "reranker_top_score": 0.88, "context_chunks_used": 3 }
    }
    ```
* **Milestone 3 Verification**: Run generation test script (`test_generation.py`). Ensure every answer includes bracketed references and source metadata maps cleanly to cited text.

---

### Phase 4: Claim-Level Citation Verification & Calibrated Abstention
**Goal:** Verify that citations actually support the statements made, and deterministically abstain when evidence is weak.

* **Task 4.1: Atomic Claim Extractor**
  * Build prompt/parser that extracts distinct factual assertions from the generated answer.
* **Task 4.2: Entailment Verification Engine**
  * Build LLM-as-judge entailment evaluator: For each `(claim, cited_chunk)` pair, classify whether the chunk logically entails the claim (`SUPPORTED` vs `UNSUPPORTED`).
* **Task 4.3: Calibrated Abstention Gate**
  * Define dual-check gate:
    1. **Retrieval Gate**: Top reranker score below threshold (e.g., score < 0.60).
    2. **Verification Gate**: Any high-salience claim classified as `UNSUPPORTED`.
  * On failure, bypass answer delivery and return structured abstention:
    ```json
    {
      "status": "ABSTAIN",
      "answer": "I do not have sufficient verified evidence in indexed documents to answer this question.",
      "confidence_score": 0.41,
      "suggested_documents": ["related_doc.md"]
    }
    ```
* **Task 4.4: FastAPI Application & Endpoints**
  * Implement `POST /v1/ingest`: File upload & background indexing.
  * Implement `POST /v1/ask`: End-to-end question answering pipeline.
  * Implement `GET /v1/health`: Qdrant and database connectivity probe.
* **Milestone 4 Verification**: Run verification test suite (`test_verification.py`). Provide deliberately contradictory/unanswerable questions; verify that 100% of unanswerable queries trigger structured abstention.

---

### Phase 5: Evaluation Harness, Benchmarking & Production Packaging
**Goal:** Provide empirical proof of system quality through a golden test benchmark, latency tracing, and containerized deployment.

* **Task 5.1: Golden Evaluation Dataset Assembly**
  * Construct `evals/dataset.json` containing 50–75 curated test questions across 4 distinct categories:
    * Keyword-heavy (exact error codes, parameters).
    * Semantic (paraphrased conceptual questions).
    * Multi-hop (answers spanning two separate sections).
    * Unanswerable (queries missing from the corpus).
* **Task 5.2: Retrieval Evaluation Engine (`evals/retrieval_eval.py`)**
  * Compute and print retrieval metrics across:
    * Dense-only vs. BM25-only vs. Hybrid (RRF) vs. Hybrid + Reranker.
  * Metrics: **Recall@K**, **Precision@K**, **MRR (Mean Reciprocal Rank)**, and **nDCG**.
* **Task 5.3: Generation Evaluation Engine (`evals/generation_eval.py`)**
  * Benchmark end-to-end answers using **Ragas**:
    * **Faithfulness** (claim grounding / hallucination rate).
    * **Answer Relevance** (directness to user query).
    * **Citation Recall** (ratio of cited claims to total verifiable claims).
* **Task 5.4: OpenTelemetry Tracing & Stage Latency Tracking**
  * Instrument each pipeline phase with tracing spans: `dense_lookup_ms`, `bm25_lookup_ms`, `rrf_fusion_ms`, `reranking_ms`, `llm_generation_ms`, `verification_ms`.
* **Task 5.5: Dockerization & Production Documentation**
  * Finalize `Dockerfile` and `docker-compose.yml` for unified single-command deployment.
  * Write `README.md` containing architecture diagrams, component walkthroughs, and **actual measured benchmark results**.
* **Milestone 5 Verification**: Run `python evals/retrieval_eval.py` and `python evals/generation_eval.py`. Generate benchmark comparison tables and verify all Docker containers start cleanly.

---

## 8. Directory Structure of the Target Repository

```text
enterprise-rag/
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI application entrypoint
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py               # /v1/ask, /v1/ingest, /v1/health
│   │   └── schemas.py              # Pydantic request/response contracts
│   ├── ingestion/
│   │   ├── parser.py               # PDF, Markdown, Text parsers
│   │   ├── chunker.py              # Hierarchical Parent-Child chunking
│   │   └── hasher.py               # SHA-256 deduplication
│   ├── retrieval/
│   │   ├── dense.py                # Qdrant client & vector search
│   │   ├── bm25.py                 # BM25 sparse lexical search
│   │   ├── fusion.py               # Reciprocal Rank Fusion (RRF)
│   │   └── reranker.py             # Cross-Encoder (bge-reranker-base)
│   ├── generation/
│   │   ├── prompt.py               # Grounded citation prompts
│   │   └── generator.py            # LLM generation coordinator
│   ├── verification/
│   │   ├── claims.py               # Atomic claim extraction
│   │   ├── verifier.py             # Claim-chunk entailment judge
│   │   └── abstention.py           # Confidence-gated abstention
│   ├── telemetry/
│   │   └── tracer.py               # OpenTelemetry tracing spans
│   └── database/
│       ├── connection.py           # PostgreSQL connection pool
│       └── document_repo.py        # Ingested documents registry
├── evals/
│   ├── dataset.json                # 50+ golden benchmark Q&As
│   ├── retrieval_eval.py           # Recall@K, MRR, nDCG benchmark
│   └── generation_eval.py          # Faithfulness, citation correctness
├── tests/
│   ├── test_ingestion.py
│   ├── test_hybrid_retrieval.py
│   ├── test_reranker.py
│   ├── test_verification.py
│   └── test_api.py
├── docker/
│   └── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md
```
