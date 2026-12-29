# Enterprise Hybrid RAG

Ask questions about your documents and get answers that cite their source. If the documents don't support an answer, the system says so instead of guessing.

**[Try the live demo](https://tanmay-enterprise-rag.malaysiawest.cloudapp.azure.com)**. There is no login, and a sample document is already loaded. It runs on a small student VM that is sometimes switched off.

![Dashboard showing a question moving through each step of the pipeline](docs/images/dashboard.png)

## What it does

- **Searches by meaning and by keyword.** Qdrant vector search and BM25 run on every question, and their results are merged by rank.
- **Reranks the best matches.** A cross-encoder reads the question and each candidate passage together to put the most relevant first.
- **Matches small passages, answers from full sections.** Short chunks make search precise. The answer is written from the whole section around them.
- **Checks its own answers.** Each claim is compared with the source it cites. Unsupported answers are withheld.
- **Shows its work.** The dashboard lights up each step as it runs, with timings and what it produced.
- **Handles documents properly.** It accepts PDF, Markdown and text files, skips exact duplicates, tracks versions, and keeps workspaces separate.

## How it works

```mermaid
flowchart TD
    subgraph ADD ["Adding a document"]
        DOC["PDF, Markdown or text"] --> HASH["SHA-256 fingerprint and duplicate check"]
        HASH --> PARSE["Parse into sections"]
        PARSE --> SUM["Write a searchable summary"]
        SUM --> CHUNK["Split sections into chunks of about 150 words"]
        CHUNK --> QD[("Qdrant<br/>vectors")]
        CHUNK --> BM[("BM25<br/>keyword index")]
        CHUNK --> PG[("PostgreSQL<br/>document records")]
    end

    subgraph ASK ["Answering a question"]
        Q["Question"] --> DS["Vector search, top 20"]
        Q --> KS["Keyword search, top 20"]
        DS --> RRF["Reciprocal rank fusion, top 20"]
        KS --> RRF
        RRF --> RR["Cross-encoder reranking, top 5"]
        RR --> CTX["Expand chunks to full sections"]
        CTX --> GEN["Write the answer with citations"]
        GEN --> VER{"Do the sources support it?"}
        VER -->|Yes| OK["Answer with citations"]
        VER -->|No| NO["No answer, with the reason"]
    end
```

| Part | Built with |
|---|---|
| API | FastAPI, with live progress streamed as each step runs |
| Vector search | Qdrant and `BAAI/bge-small-en-v1.5` embeddings |
| Keyword search | BM25 (`rank-bm25`), held in memory and saved to disk |
| Reranking | `BAAI/bge-reranker-base` cross-encoder |
| Answers | OpenAI `gpt-4o-mini` if a key is set. Otherwise, a sentence copied from the best matching section |
| Records | PostgreSQL |
| Deployment | Docker Compose, Caddy (HTTPS), GitHub Actions, Azure VM |

## Results

### Finding the right document

Measured on [SciFact](https://github.com/allenai/scifact), a public benchmark: 5,183 documents and 300 test questions.

| Setup | Right document first | Right document in top 5 |
|---|:---:|:---:|
| BM25 only | 51.7% | 71.0% |
| Vector search only | 60.0% | 78.7% |
| **Full pipeline** | **61.0%** | **77.7%** |

The full pipeline put a correct document first for 18% more questions than BM25 alone (183 against 155). Most of that gain comes from vector search. The difference between vector search alone and the full pipeline is within noise on this dataset.

### Searching small passages instead of full sections

Measured with 1,500 questions on long Wikipedia articles from [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), using hybrid search without reranking.

| What gets searched | Right section first | Right section in top 3 |
|---|:---:|:---:|
| Full sections, up to about 800 words | 51.1% | 76.3% |
| **Chunks of about 150 words** | **75.3%** | **91.9%** |

### Catching unsupported claims

Measured with claims from SciFact, checked against the document they cite.

| Test | Result |
|---|:---:|
| Numbers changed in a correct claim (75 claims) | 87% flagged |
| Claim cited to an unrelated document (456) | 99% flagged |
| Claim cited to a similar but wrong document (456) | 40% flagged |
| Claim that contradicts its source (237) | 20% flagged |
| Correct claim (456) | 17% wrongly flagged |

The checker compares words and numbers, so it is good at catching changed figures and weak at spotting contradictions. A natural language inference model would be the next improvement.

These runs used the project's own chunking, BM25, fusion, reranking and claim checking, with exact in-memory vector search in place of Qdrant.

## Run it locally

You need Docker. The first build downloads the models and can take 30 minutes.

```bash
git clone https://github.com/TanmayJainModi/Enterprise_RAG_Framework.git
cd Enterprise_RAG_Framework
docker compose up --build
```

Then open <http://localhost:8000/dashboard>, or <http://localhost:8000/docs> for the API reference. Select **Add documents**, then **Add the sample SLA policy**, to have something to ask about.

<details>
<summary>Run the API without Docker, for development</summary>

Start only the databases, then run the API from a Python 3.11 environment. In PowerShell:

```powershell
docker compose up -d qdrant postgres
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      # then change the D:\ paths to suit your computer

$env:HF_HOME = "$PWD\.cache\huggingface"
$env:HF_HUB_OFFLINE = "0"        # first run only, to download the models
uvicorn app.main:app --port 8001 --reload
```

The dashboard is then at <http://localhost:8001/dashboard>.
</details>

### Settings

Set these in `.env`. The full list is in [.env.example](.env.example).

| Setting | Default | What it does |
|---|---|---|
| `OPENAI_API_KEY` | empty | Turns on answers and summaries written by a language model |
| `LLM_MODEL` | `gpt-4o-mini` | Which OpenAI model to use |
| `TOP_CANDIDATES_FUSED` | `20` | How many passages are reranked |
| `RRF_DENSE_WEIGHT`, `RRF_SPARSE_WEIGHT` | `0.7`, `0.3` | How much each search counts |
| `RELEVANCE_THRESHOLD` | `0.60` | Below this score, an answer copied from the text is withheld, and one from the language model needs every claim supported |
| `MAX_UPLOAD_MB` | `10` | Largest upload |
| `PUBLIC_DEMO` | `0` | Turns on the limits described under [Deployment](#deployment) |

The `docker-compose.yml` used above doesn't read the settings in `.env`. Add them to its `rag_api` environment section, or run the API without Docker.

## API

| Method and path | What it does |
|---|---|
| `POST /v1/ask` | Answer a question |
| `POST /v1/ingest` | Add a document |
| `GET /v1/documents` | List a workspace's documents |
| `DELETE /v1/documents` | Remove a document and all its versions |
| `GET /v1/config` | Show the active settings |
| `GET /v1/health` | Check that Qdrant and PostgreSQL are reachable |
| `POST /v1/ask/stream`, `POST /v1/ingest/stream` | The same work, with one JSON event per line as each step runs |

Add a document, then ask about it:

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -F "file=@data/sample_docs/company_sla_policy.txt" \
  -F "tenant_id=enterprise_corp"

curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the required engineering response time for Severity 1 incidents?", "tenant_id": "enterprise_corp"}'
```

A response from the live demo, shortened:

```json
{
  "status": "SUCCESS",
  "answer": "Critical Severity 1 incidents (system unavailable for more than 50% of active enterprise tenants) require an initial engineering response within 15 minutes and continuous hourly status updates until resolution [1].",
  "confidence_score": 0.8655,
  "citations": [
    { "citation_id": 1, "filename": "company_sla_policy.txt", "section": "Section 2", "score": 0.731 }
  ],
  "verification_report": { "total_claims": 1, "supported_claims": 1, "is_fully_grounded": true },
  "latency_ms": { "dense_lookup_ms": 27.04, "bm25_lookup_ms": 0.19, "rerank_ms": 1318.22, "total_ms": 1345.94 }
}
```

`status` is `SUCCESS`, `FLAGGED` (some claims could not be matched to a source) or `ABSTAIN` (not enough evidence to answer). Reranking takes nearly all of the time, and takes longer with more or larger passages.

## Deployment

Every push to `main` starts a GitHub Actions run that waits for manual approval. Once approved, it connects to the VM over SSH. The VM then pulls that exact commit, rebuilds and restarts.

- **Workflow:** [.github/workflows/deploy.yml](.github/workflows/deploy.yml)
- **Server settings:** [docker-compose.prod.yml](docker-compose.prod.yml), used on top of `docker-compose.yml`
- **HTTPS:** Caddy gets and renews the certificate. Only Caddy accepts web traffic, and the databases are not exposed.

The demo has no logins, so `PUBLIC_DEMO=1` adds limits:

- Each browser gets its own workspace, and documents are deleted after about a day.
- Each visitor can ask 10 questions a minute and make 6 uploads every 10 minutes.
- Each workspace holds up to 5 documents, of up to 3 MB each.

Please don't upload anything confidential.

## Tests and evaluations

```bash
pytest tests/ -v                  # some tests need Qdrant and PostgreSQL running
python evals/retrieval_eval.py    # quick check of search
python evals/generation_eval.py   # quick check of answers and refusals
```

The two evaluation scripts use 12 questions about one short document. They show that the pipeline works, but are too easy to compare setups. They also contain `D:\` paths that need changing on other computers.

## Known limitations

- With the default weights, keyword search reorders what vector search found but rarely adds passages of its own.
- Claim checking compares words and numbers, not meaning.
- After a document is updated, some chunks from the older version can stay searchable. Removing the document clears every version.
- Each question stands alone. There is no conversation memory.
- Workspaces keep documents apart, but without logins they are not a security boundary.

## Project layout

```text
app/
  api/            Routes, request formats and public demo limits
  database/       PostgreSQL connection and tables
  generation/     Context expansion and answer writing
  ingestion/      Parsing, fingerprints, chunking and summaries
  retrieval/      Vector search, BM25, rank fusion and reranking
  static/         Dashboard (one HTML file)
  telemetry/      Step timings and live progress events
  verification/   Claim checking and refusals
data/sample_docs/ Sample SLA policy
evals/            Quick evaluation scripts and questions
tests/            Automated tests
```
