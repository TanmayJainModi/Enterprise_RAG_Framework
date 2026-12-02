# Enterprise Hybrid RAG Platform: Interview Defense & Technical Architecture Guide

This guide contains the structured answers to the 12 core technical interview questions covering architecture, design decisions, failure modes, trade-offs, and empirical benchmarks.

---

### 1. Intro: 30-Second Summary
> *"I built an **Enterprise Hybrid RAG & Retrieval Intelligence Platform** designed to solve the five fundamental reliability flaws of naive RAG: semantic drift, out-of-vocabulary blindness, context fragmentation, lost-in-the-middle reranking penalty, and ungrounded hallucinations.  
> The system pairs a **dual-index hybrid retrieval engine** (Dense Qdrant + Sparse BM25 fused with RRF) and a **Cross-Encoder neural reranker** with **hierarchical parent-child indexing** and an automated **claim-level citation verification guardrail**. In empirical evaluations against a golden dataset, it delivers a **1.000 MRR**, **100% claim faithfulness**, and **0.0% hallucination rate** with calibrated abstention."*

---

### 2. Problem: What problem does it solve, and for whom?
* **For Whom:** Enterprise knowledge workers, legal/compliance teams, SREs, and customer support engineers who need exact, reliable answers from internal technical documentation, SLAs, and policies.
* **The Problem:** Naive RAG (simple vector search + basic LLM prompt) is unacceptable in enterprise domains because:
  1. Vector search fails on exact keywords, error codes, and policy numbers (e.g., `"99.95% uptime"` or `"Severity 1"`).
  2. Fixed 500-token chunks slice sentences in half, causing the LLM to miss prerequisite conditions or tables.
  3. LLMs confidently hallucinate facts and fabricate citation brackets when the retrieved context lacks an answer.

---

### 3. Why this problem: Why did you pick it? Who needs it?
* **Why:** In consumer chatbots, a 5% hallucination rate is tolerated; in enterprise SLAs, financial audits, or medical systems, a single hallucination can trigger compliance violations, breach of contract, or severe operational outages.
* **The Gap:** Most tutorials and prototype wrappers stop at `similarity_search(query) -> prompt`. I wanted to engineer a production-ready, defensively architected system that treats citation verification, latency telemetry, and abstention as first-class architectural components.

---

### 4. Alternatives: What else did you consider, and why did you build it this way? Why not use an existing tool?
* **LangChain / LlamaIndex Out-of-the-Box:**  
  * *Why rejected:* They are excellent for quick prototyping, but their high-level abstractions hide critical execution details (e.g., hidden prompt templates, uncontrolled async event loops, and opaque ranking math). In production, you need granular control over rank fusion formulas, token budget packing, and low-latency threadpool dispatch.
* **Dense-Only Vector Search (Vanilla Embeddings):**  
  * *Why rejected:* Bi-encoders compress entire chunks into single points in vector space. They suffer from semantic drift and struggle with exact SKU/acronym retrieval where lexical term frequency matters.
* **Managed Services (Amazon Kendra / Azure AI Search):**  
  * *Why rejected:* Proprietary black boxes that prevent custom claim-level entailment verification, custom cross-encoder thresholding, and on-prem air-gapped deployments.

---

### 5. Architecture: Walk me through how it works end to end

```text
[ Document Ingestion ]
Raw File (PDF/MD/TXT) ──> SHA-256 Deduplication
                      ──> Hierarchical Chunker ──> Child (200t)  ──> Qdrant (Dense Vector)
                                               ──> Parent (800t) ──> BM25 Index + PostgreSQL

[ Query & Retrieval ]
User Query ──┬──> Dense Search (Cosine, Top-20) ──┐
             └──> Sparse Search (BM25, Top-20)   ──┴──> Reciprocal Rank Fusion (k=60)
                                                                 │
                                                       (Top-10 Candidates)
                                                                 │
                                                    Cross-Encoder Reranker (Top-3)
                                                                 │
[ Generation & Verification ]                                    ▼
Prompt <── Hierarchical Context Expansion (Map Child IDs to Parent 800t Windows)
   │
   ▼
Grounded Generator (Strict [1], [2] Citation Syntax)
   │
   ▼
Dual-Check Guardrail:
   ├── 1. Cross-Encoder Score >= 0.10? ──(No)──> ABSTAIN ("Insufficient context")
   └── 2. Claim-Level Entailment Audit:
          • Extract atomic claims via regex boundaries
          • Map claims to cited parent blocks
          • Lexical entailment check >= 80%? ──(No)──> ABSTAIN ("Failed audit")
                                             ──(Yes)─> Verified Answer + Citations + Latency Telemetry
```

---

### 6. Hardest part: What was the hardest technical problem, and how did you solve it?
* **Problem 1: The Context Resolution Dilemma (Precision vs. Coherence).**  
  * Small chunks (150–200 tokens) yield high vector retrieval precision, but strip the LLM of necessary context. Large chunks (800–1000 tokens) preserve coherence, but dilute the vector embedding, causing retrieval misses.  
  * *Solution:* **Hierarchical Parent-Child Indexing**. We index fine-grained child chunks into Qdrant for search precision, but store pointers to their broader 800-token parent document sections. At retrieval time, a deduplicating context expander resolves child chunks back to their parents, giving the LLM the entire surrounding section without redundant prompt bloat.
* **Problem 2: CPU-Bound Transformer Inference Blocking the FastAPI Event Loop.**  
  * Running `bge-reranker-base` inference in an `async def` FastAPI route blocked the main thread's `asyncio` event loop on Windows, causing concurrent health probes and socket connections to timeout.  
  * *Solution:* Intentionally structured the route as a synchronous `def` function. FastAPI automatically delegates synchronous handlers to its internal `anyio` worker threadpool, isolating PyTorch/OpenMP matrix operations from the non-blocking I/O loop.

---

### 7. Ownership: What did you build yourself, what came from libraries, and where did AI tools help?
* **Built Myself:**  
  * The entire core architecture: canonical text normalizer, hierarchical parent-child chunker, Reciprocal Rank Fusion algorithm, hierarchical context deduplication engine, regex-based claim extractor, lexical entailment verification judge, microsecond stage latency timer, and the golden evaluation harness.
* **From Libraries:**  
  * `sentence-transformers` for embedding and cross-encoder inference (`BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-base`).
  * `rank-bm25` for sparse token frequency scoring.
  * `qdrant-client` and `psycopg` for database drivers.
  * `FastAPI` and `Pydantic v2` for REST routing and schema validation.
* **AI Assistance:**  
  * Used AI to brainstorm edge cases for adversarial unanswerable questions in `dataset.json`, draft initial test boilerplate, and troubleshoot platform-specific OpenMP/Torch library behaviors on Windows.

---

### 8. Evaluation: How do you know it works? What did you measure, and how?
Constructed an evaluation framework (`evals/`) using a 12-query golden benchmark dataset testing keyword lookups, semantic reasoning, multi-hop queries, and unanswerable traps:
1. **Retrieval Benchmark (`evals/retrieval_eval.py`):**
   * Measured **Hit@1, Hit@3, Hit@5, MRR (Mean Reciprocal Rank), and nDCG@5**.
   * *Empirical Result:* The two-stage Hybrid (RRF) + Cross-Encoder Reranker achieved **1.000 MRR** and **1.000 nDCG@5**, outperforming dense-only and BM25-only baselines.
2. **Generation Benchmark (`evals/generation_eval.py`):**
   * Measured **Calibrated Abstention Accuracy** on unanswerable queries: **100.00%**.
   * Measured **Hallucination Rate**: **0.00%** (target was $< 5\%$).
   * Measured **Overall Claim Faithfulness**: **100.00%** across all audited atomic claims.

---

### 9. Failures: What went wrong or doesn’t work well yet?
* **Pure Lexical Retrieval on Non-Overlapping Semantic Queries:** When testing BM25 alone on semantic queries (e.g., asking for *"cryptographic standards during network transmission"* when the doc says *"in transit via TLS 1.3"*), BM25 returned zero matching chunks. This empirically proved why Dense-Only or Hybrid retrieval is strictly necessary.
* **Sentence Splitter Fragility on Technical Formatting:** Early versions of the claim extractor split sentences on any period followed by a space. When documents contained technical strings like `99.95% uptime` or bullet points with newlines, it created fragmented pseudo-claims that lacked citations, causing false abstentions. We resolved this by refining the regex boundary rules to ignore numeric decimals and handle Markdown lists properly.

---

### 10. Scale: What would break at 10x load or data, and how would you fix it?
* **At 10x Data (100k+ enterprise documents):**
  * *What breaks:* The in-memory BM25 index (`rank-bm25`) will consume excessive RAM and slow down initialization.
  * *Fix:* Migrate BM25 to PostgreSQL's native `tsvector` with GIN indexes or an external inverted index like OpenSearch/Elasticsearch with sharded partitions.
* **At 10x Load (1,000 concurrent queries/sec):**
  * *What breaks:* The Cross-Encoder reranker (`bge-reranker-base`). Unlike bi-encoders that compare precomputed vectors, cross-encoders run full BERT cross-attention at inference time, creating a severe GPU/CPU bottleneck.
  * *Fix:* 
    1. Decouple reranking into an asynchronous Triton Inference Server or vLLM worker pool with dynamic batching.
    2. Add semantic caching (e.g., GPTCache / Redis) on query embeddings to bypass the reranker for frequent or near-identical queries.

---

### 11. Trade-offs: What did you trade off?
* **Latency vs. Accuracy (The Reranker Trade-off):**  
  * A bi-encoder dense lookup takes ~2ms. Adding the cross-encoder reranker adds ~40–50ms of CPU inference time. I accepted this latency tax because in enterprise SLAs and legal policies, ranking precision and avoiding false positives are far more important than raw sub-10ms response times.
* **Strict Guardrails vs. Recall (The Abstention Trade-off):**  
  * The dual-check guardrail requires $\ge 80\%$ claim faithfulness and $\ge 0.10$ cross-encoder score. If the model generates a partially supported explanation, the guardrail rejects it entirely. We trade off answering borderline queries in favor of maintaining a **0.0% hallucination rate**.
* **Storage Footprint vs. Context Quality:**  
  * Storing both child vectors and parent document windows roughly doubles our metadata storage requirements in PostgreSQL, but it completely eliminates the context fragmentation issue.

---

### 12. Next: What would you do differently, or add next?
1. **ColBERT / Late-Interaction Reranking:** Explore models like ColBERTv2 / PLAID to obtain cross-encoder-grade accuracy at token-level vector search speeds (reducing reranking latency from 45ms to <10ms).
2. **Dynamic Context Chunk Expansion (Window Sliding):** Instead of static parent chunks, implement a dynamic token window that merges adjacent child chunks only when high-scoring hits occur consecutively.
3. **Async Streaming Citations:** Stream tokens via Server-Sent Events (SSE) while evaluating claim entailment on the fly at sentence punctuation boundaries, reducing the user's perceived Time-to-First-Token (TTFT).
