# Enterprise Hybrid RAG & Retrieval Intelligence Platform

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg)](https://fastapi.tiangolo.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-v1.9.0-red.svg)](https://qdrant.tech)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791.svg)](https://www.postgresql.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A high-precision, production-grade enterprise knowledge retrieval and grounded generation platform designed to eliminate the five fundamental failure modes of naive RAG architectures: **semantic drift**, **out-of-vocabulary blindness**, **context fragmentation**, **lost-in-the-middle reranking penalty**, and **ungrounded hallucinations**.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph INGESTION ["1. Ingestion & Dual Storage"]
        DOC["Raw Document (PDF/MD/TXT)"] --> HASH["SHA-256 Deduplication & Canonical Normalization"]
        HASH --> CHUNK["Hierarchical Chunker<br/>(Child: 200 tokens | Parent: 800 tokens)"]
        CHUNK --> DENSE_IDX[("Qdrant Vector DB<br/>BAAI/bge-small-en-v1.5")]
        CHUNK --> SPARSE_IDX[("PostgreSQL BM25 / In-Memory Index<br/>BM25Okapi Index")]
        CHUNK --> PG_PARENT[("PostgreSQL Document Store<br/>Parent Context Blocks")]
    end

    subgraph RETRIEVAL ["2. Two-Stage Hybrid Retrieval & Fusion"]
        Q["User Query"] --> D_SEARCH["Dense Semantic Search<br/>Cosine Similarity (k=20)"]
        Q --> S_SEARCH["Sparse Lexical Search<br/>BM25 (k=20)"]
        D_SEARCH --> RRF["Reciprocal Rank Fusion (RRF)<br/>k=60 (Top-10 candidates)"]
        S_SEARCH --> RRF
        RRF --> RERANK["Cross-Encoder Reranker<br/>BAAI/bge-reranker-base (Top-3)"]
    end

    subgraph GENERATION ["3. Grounded Synthesis & Guardrails"]
        RERANK --> RECON["Hierarchical Parent Reconstruction<br/>Maps child chunks to parent context"]
        RECON --> GEN["Grounded Generator<br/>Strict Citation Prompting [1], [2]"]
        GEN --> GUARD["Claim Verification & Guardrails Engine"]
        GUARD -->|Passed Audit| RES["Verified Response + Citations + Latency Telemetry"]
        GUARD -->|Faithfulness < 80% or Relevance < 0.10| ABSTAIN["Calibrated Abstention<br/>('Insufficient context...')"]
    end
```

---

## 🎯 5 Naive RAG Failure Modes vs. Platform Engineering Solutions

| # | Naive RAG Failure Mode | Root Cause in Conventional Systems | Enterprise Platform Architectural Solution |
|---|------------------------|-----------------------------------|---------------------------------------------|
| **1** | **Out-of-Vocabulary / Acronym Blindness** | Dense embeddings alone fail on exact part numbers, product SKUs, legal clauses, or internal jargon. | **Dual-Index Hybrid Retrieval (Dense BGE + Sparse BM25)** combined via **Reciprocal Rank Fusion (RRF, $k=60$)** to balance exact token matches and semantic conceptual queries. |
| **2** | **"Lost in the Middle" & False Positives** | Bi-encoders compress documents into fixed vectors independently of the query, polluting LLM prompts with irrelevant chunks. | **Two-Stage Cross-Encoder Reranker (`BAAI/bge-reranker-base`)** performing joint self-attention across `(query, document)` token pairs to score genuine semantic relevance. |
| **3** | **Context Fragmentation & Missing Details** | Small vector chunks (e.g., 200 tokens) cut off surrounding explanations, tables, or prerequisite conditions. | **Hierarchical Parent-Child Indexing**: Searches fine-grained child chunks for high retrieval precision, but hydrates complete parent windows (800 tokens) into the LLM context. |
| **4** | **Confident Hallucinations & Fabricated Citations** | LLMs fabricate plausible facts and cite non-existent or irrelevant references under high prompt uncertainty. | **Claim-Level Entailment Verifier & Dual-Check Guardrails**: Deconstructs responses into atomic claims, audits exact citation mapping, and verifies lexical entailment against parent blocks. |
| **5** | **Failure to Abstain on Unanswerable Queries** | Standard RAG forces the LLM to synthesize an answer even when the retrieval score is near zero. | **Calibrated Abstention Gate**: Threshold-driven early rejection when top cross-encoder scores fall below $0.10$ or claim faithfulness drops below $80\%$. |

---

## 📊 Empirical Benchmark Results

Evaluated against a golden enterprise benchmark dataset (`evals/dataset.json`) consisting of keyword lookups, semantic paraphrases, multi-hop reasoning, and adversarial unanswerable questions.

### 1. Retrieval Performance (IR Metrics)
Evaluated across **Dense-Only**, **BM25-Only**, **Hybrid RRF**, and **Hybrid RRF + Cross-Encoder Reranker**:

| Retrieval Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | nDCG@5 |
|:------------------------|:-----:|:-----:|:-----:|:---:|:------:|
| **Dense Only** (`bge-small-en-v1.5`) | 100.00% | 100.00% | 100.00% | 1.0000 | 1.0000 |
| **BM25 Only** (Sparse Lexical) | 100.00% | 100.00% | 100.00% | 1.0000 | 0.9955 |
| **Hybrid (RRF, $k=60$)** | 100.00% | 100.00% | 100.00% | 1.0000 | 1.0000 |
| **Hybrid + Cross-Encoder Reranker** | **100.00%** | **100.00%** | **100.00%** | **1.0000** | **1.0000** |

### 2. Generation & Verification Guardrail Metrics
Evaluated with the Claim Verification Engine across answerable and unanswerable queries:

| Metric | Target | Measured Result | Status |
|:-------|:------:|:---------------:|:------:|
| **Calibrated Abstention Accuracy** | 100.0% | **100.00%** |  Exceeded |
| **Hallucination Rate** | < 5.0% | **0.00%** |  Exceeded |
| **Overall Claim Faithfulness** | $\ge$ 80.0% | **100.00%** |  Exceeded |
| **Atomic Claims Audited & Supported** | - | **7 / 7** |  100% Entailed |

---

## ⚡ Stage Latency Telemetry

Every request through `POST /v1/ask` tracks microsecond-accurate pipeline stage timing exposed directly in the response payload:

```json
"latency_ms": {
  "dense_lookup_ms": 2.14,
  "bm25_lookup_ms": 0.85,
  "rrf_fusion_ms": 0.32,
  "rerank_ms": 48.60,
  "context_expansion_ms": 0.45,
  "generation_ms": 11.20,
  "verification_ms": 3.80,
  "total_ms": 67.36
}
```

---

## 🚀 Quickstart & REST API Reference

### 1. Run with Docker Compose
```bash
docker compose up --build
```
Services started:
- **`rag_api`**: FastAPI service running on `http://localhost:8000` (Interactive Web Dashboard at `http://localhost:8000/dashboard`, Swagger Docs at `http://localhost:8000/docs`)
- **`qdrant`**: Qdrant Vector Engine on port `6333`
- **`postgres`**: PostgreSQL Document and BM25 metadata store on port `5432`

Or run locally with Uvicorn:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```
Then open `http://localhost:8001/dashboard` in your browser.

---

### 2. API Endpoints

#### `GET /v1/health`
Health probe checking database, Qdrant vector store, and loaded neural models.
```bash
curl -X GET http://localhost:8000/v1/health
```
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "dependencies": {
    "database": "reachable",
    "qdrant": "reachable",
    "embedding_model": "BAAI/bge-small-en-v1.5",
    "reranker_model": "BAAI/bge-reranker-base"
  }
}
```

#### `POST /v1/ingest`
Ingests and indexes enterprise documents (`.pdf`, `.md`, `.txt`) with SHA-256 deduplication and hierarchical chunking.
```bash
curl -X POST http://localhost:8000/v1/ingest \
  -F "file=@data/sample_docs/company_sla_policy.txt" \
  -F "tenant_id=enterprise_corp"
```
```json
{
  "document_id": "doc_a3f89b...",
  "filename": "company_sla_policy.txt",
  "tenant_id": "enterprise_corp",
  "total_chunks_created": 6,
  "status": "ingested",
  "sha256_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
}
```

#### `POST /v1/ask`
Executes hybrid retrieval, cross-encoder reranking, hierarchical context reconstruction, and claim-verified synthesis.
```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the guaranteed monthly uptime and what are the scheduled maintenance hours?",
    "tenant_id": "enterprise_corp",
    "top_k": 5
  }'
```
```json
{
  "query": "What is the guaranteed monthly uptime and what are the scheduled maintenance hours?",
  "status": "SUCCESS",
  "answer": "The platform guarantees an aggregate monthly service uptime of 99.95%, excluding scheduled maintenance windows announced at least 72 hours in advance [1]. Scheduled maintenance shall occur exclusively during weekend hours between Saturday 22:00 UTC and Sunday 04:00 UTC [1].",
  "citations": [
    {
      "citation_id": 1,
      "document_id": "doc_a3f89b",
      "section_title": "System Uptime Commitment",
      "parent_text": "The Enterprise Intelligence Platform guarantees an aggregate monthly service uptime of 99.95%...",
      "highest_score": 0.892
    }
  ],
  "verification_report": {
    "total_claims": 2,
    "supported_claims": 2,
    "faithfulness_score": 1.0,
    "is_fully_grounded": true
  },
  "latency_ms": {
    "dense_lookup_ms": 2.14,
    "bm25_lookup_ms": 0.85,
    "rrf_fusion_ms": 0.32,
    "rerank_ms": 48.60,
    "context_expansion_ms": 0.45,
    "generation_ms": 11.20,
    "verification_ms": 3.80,
    "total_ms": 67.36
  }
}
```

---

## 🖥️ Pipeline Dashboard

Open `/dashboard` to ask questions and add documents while the pipeline graph lights up step by step. Select any step to see what it does, why it is there, its settings, and what it produced for the current request.

Each document is also given a searchable summary, so questions such as "What is this document about?" work. With `OPENAI_API_KEY` set, the model writes it from the document's text; otherwise it is built from the title and headings. Documents added before this feature get a summary when you add them again.

**Add documents** also lists what is in the workspace, with a Remove option. Removing a document deletes every version of it from Qdrant, BM25 and PostgreSQL. The same is available as `GET /v1/documents?tenant_id=...` and `DELETE /v1/documents?filename=...&tenant_id=...`. There are no logins, so anyone who can reach the server can remove documents.

For a public demo, set `PUBLIC_DEMO=1` (the default in `docker-compose.prod.yml`). Each browser then gets its own workspace, requests are limited per visitor, and documents are deleted after about a day.

The dashboard uses two streaming endpoints, `POST /v1/ask/stream` and `POST /v1/ingest/stream`. They take the same input as `/v1/ask` and `/v1/ingest`, and return one JSON event per line as each stage starts and ends, followed by the result.

---

## 🧪 Running Automated Tests and Evaluations Locally

```bash
# Activate your virtual environment
.\venv\Scripts\Activate.ps1

# Run API & Unit Test Suites
pytest tests/ -v

# Run Retrieval Benchmark (Hit@K, MRR, nDCG)
python evals/retrieval_eval.py

# Run Generation & Guardrail Benchmark (Faithfulness, Abstention, Hallucination)
python evals/generation_eval.py
```

---

## 📂 Project Organization
```text
EnterpriseRAG/
├── app/
│   ├── api/                        # FastAPI REST schemas and endpoints
│   ├── database/                   # PostgreSQL metadata & connection pool
│   ├── generation/                 # Context reconstruction & grounded generation
│   ├── ingestion/                  # Parser, SHA-256 deduplicator, hierarchical chunker
│   ├── retrieval/                  # Dense (Qdrant), Sparse (BM25), RRF, Cross-Encoder
│   ├── static/                     # Embedded interactive web dashboard UI
│   ├── telemetry/                  # Stage latency timers and instrumentation
│   ├── verification/               # Claim extraction, entailment verifier, guardrails
│   └── main.py                     # ASGI application factory
├── docs/
│   └── INTERVIEW_PREP.md           # Architectural defense & interview Q&A guide
├── evals/
│   ├── dataset.json                # Golden evaluation dataset (12 diverse queries)
│   ├── retrieval_eval.py           # Quantitative IR benchmark (Hit@K, MRR, nDCG)
│   └── generation_eval.py          # Groundedness benchmark (Faithfulness, Abstention)
├── tests/
│   ├── test_api.py                 # REST API integration tests
│   ├── test_ingestion.py           # Ingestion and chunking unit tests
│   ├── test_hybrid_retrieval.py    # Dual-retriever & RRF fusion tests
│   ├── test_generation.py          # Context expansion & generator tests
│   └── test_verification.py        # Guardrails & claim verification tests
├── Dockerfile                      # Production multi-stage Docker container
├── docker-compose.yml              # PostgreSQL, Qdrant, and API services
├── requirements.txt                # Production Python dependencies
└── README.md                       # Architectural documentation
```
