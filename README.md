# Enterprise Hybrid RAG

Ask questions about your documents and get answers that cite their source. If the documents don't support an answer, the system says so instead of guessing.

**[Try the live demo](https://tanmay-enterprise-rag.malaysiawest.cloudapp.azure.com)**. There is no login, and a sample document is already loaded. It runs on a small student VM that is sometimes switched off.

![Dashboard showing a question moving through each step of the pipeline](docs/images/dashboard.png)

## What it does

- **Searches by meaning and by keyword.** Qdrant vector search and BM25 run on every question, and their results are merged by rank.
- **Connects facts across documents.** Graph search follows shared names from one passage to another, so a question can be answered from several documents together.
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
        DS --> GS["Graph search, top 20"]
        KS --> GS
        GS --> RRF["Reciprocal rank fusion of all three, top 20"]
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
| Graph search | Personalized PageRank over a graph of names and the passages that mention them, built in memory with SciPy |
| Reranking | `BAAI/bge-reranker-base` cross-encoder |
| Answers | Gemini `gemini-3.1-flash-lite`, or OpenAI `gpt-4o-mini`. Without a key, a sentence copied from the best matching section |
| Records | PostgreSQL |
| Deployment | Docker Compose, Caddy (HTTPS), GitHub Actions, Azure VM |

## Results

| Strength | Result | Measured on |
|---|---|---|
| **Finds the right document** | Ranked first for **17% more questions** than BM25 keyword search (60.7% against 51.7%) | [SciFact](https://github.com/allenai/scifact): 5,183 documents, 300 questions |
| **Finds the right section** | In the top 3 for **93% of questions**, up from 81% when searching full sections | [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/): long Wikipedia articles, 1,500 questions |
| **Connects two documents** | Found both needed articles for **87% of questions**, up from 82% without graph search | [HotpotQA](https://hotpotqa.github.io/): 9,760 passages, 700 questions that need two articles |
| **Catches changed figures** | Flagged **87%** of correct claims after their numbers were altered | 75 SciFact claims |
| **Catches unrelated citations** | Flagged **99%** of claims cited to an unrelated document | 456 SciFact claims |

The first result is the full pipeline. The second compares chunks of about 150 words with sections of up to about 800, using vector and keyword search without reranking. The third counts questions where both articles were in the final top 5. All runs used the project's own chunking, BM25, fusion, reranking and claim checking, with exact in-memory vector search in place of Qdrant.

## Engineering highlights

- **Deployed and public.** It runs on Azure over HTTPS, with a manual approval before every release.
- **Observable.** Every answer includes the time each step took, and the dashboard shows what each step produced.
- **Safe to retry.** If removing a document fails partway, it stays listed, and removing it again finishes the job.
- **Keeps answering when a model is busy.** It switches to a backup model, then tries the first one again.
- **Works without an LLM.** With no API key, it answers with sentences copied from the source.
- **Built for shared use.** The public demo has a workspace per browser, limits per visitor, a queue for busy periods and daily cleanup.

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
| `GEMINI_API_KEY` or `OPENAI_API_KEY` | empty | Turns on answers and summaries written by a language model. Gemini is used if both are set |
| `LLM_MODEL` | `gemini-3.1-flash-lite` or `gpt-4o-mini` | Which model to try first |
| `GRAPH_SEARCH` | `1` | Set to `0` to turn graph search off |
| `TOP_CANDIDATES_FUSED` | `20` | How many passages are reranked |
| `RRF_DENSE_WEIGHT`, `RRF_SPARSE_WEIGHT`, `RRF_GRAPH_WEIGHT` | `0.6`, `0.4`, `0.8` | How much each search counts |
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

`status` is `SUCCESS`, `FLAGGED` (some claims could not be matched to a source) or `ABSTAIN` (not enough evidence to answer).

## Deployment

Every push to `main` starts a GitHub Actions run that waits for manual approval. Once approved, it connects to the VM over SSH. The VM then pulls that exact commit, rebuilds and restarts.

- **Workflow:** [.github/workflows/deploy.yml](.github/workflows/deploy.yml)
- **Server settings:** [docker-compose.prod.yml](docker-compose.prod.yml), used on top of `docker-compose.yml`
- **HTTPS:** Caddy gets and renews the certificate. Only Caddy accepts web traffic, and the databases are not exposed.

The demo has no logins, so `PUBLIC_DEMO=1` adds limits:

- Each browser gets its own workspace, and documents are deleted after about a day.
- Each visitor can ask 10 questions a minute and make 6 uploads every 10 minutes.
- Each workspace holds up to 5 documents, of up to 3 MB each.

Text from uploaded documents is sent to Gemini to write answers, so please don't upload anything confidential.

## Tests and evaluations

```bash
pytest tests/ -v                  # some tests need Qdrant and PostgreSQL running
python evals/retrieval_eval.py    # quick check of search
python evals/generation_eval.py   # quick check of answers and refusals
```

The two evaluation scripts contain `D:\` paths that need changing on other computers.

## Project layout

```text
app/
  api/            Routes, request formats and public demo limits
  database/       PostgreSQL connection and tables
  generation/     Context expansion, language models and answer writing
  ingestion/      Parsing, fingerprints, chunking and summaries
  retrieval/      Vector search, BM25, graph search, rank fusion and reranking
  static/         Dashboard (one HTML file)
  telemetry/      Step timings and live progress events
  verification/   Claim checking and refusals
data/sample_docs/ Sample SLA policy
evals/            Quick evaluation scripts and questions
tests/            Automated tests
```
