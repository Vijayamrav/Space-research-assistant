# Space Research RAG Pipeline

A production-quality Retrieval-Augmented Generation (RAG) system purpose-built for
space science papers. It combines local sentence-transformer embeddings, Pinecone vector search, BM25
sparse retrieval, cross-encoder reranking, and a free LLaMA 3.1 model via OpenRouter
to deliver cited, streaming answers from ingested arXiv PDFs.

---

## Architecture

```
┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────────────┐
│  PDF     │──▶│  Loader  │──▶│ Chunker  │──▶│    Embedder     │
│ (arXiv)  │   │(PyMuPDF) │   │ 512 tok  │   │  all-MiniLM-L6  │
└──────────┘   └──────────┘   └──────────┘   └────────┬────────┘
                                                        │  upsert
                                                        ▼
                                               ┌─────────────────┐
                                               │    Pinecone     │
                                               │  Vector Store   │
                                               └────────┬────────┘
                                                        │
              ┌─────────────────────────────────────────┤
              │                                         │
  ┌───────────┴──────────┐              ┌───────────────┴──────────┐
  │     BM25 Search      │              │    Dense Search          │
  │  (rank_bm25, in-mem) │              │    (Pinecone cosine)     │
  └───────────┬──────────┘              └───────────────┬──────────┘
              │                                         │
              └──────────────┬──────────────────────────┘
                             ▼
                  ┌──────────────────────┐
                  │     RRF Fusion       │
                  │  score = 1/(rank+60) │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │      Reranker        │
                  │  CrossEncoder        │
                  │  ms-marco-MiniLM-L6  │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │     Generator        │
                  │  OpenRouter stream   │
                  │  LLaMA 3.1 8B free   │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │  Streaming Response  │
                  │  + Citations JSON    │
                  └──────────────────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| PDF Parsing | PyMuPDF (`fitz`) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, local) |
| Vector Store | Pinecone (serverless, cosine metric) |
| Sparse Search | `rank_bm25` (BM25Okapi, in-memory) |
| Fusion | Reciprocal Rank Fusion (RRF, k=60) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | OpenRouter → LLaMA 3.1 8B Instruct (free) |
| API Framework | FastAPI + Uvicorn (async, SSE streaming) |
| Logging | `structlog` (structured JSON) |

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/vijayvarma02/space-rag.git
cd space-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
cd backend && pip install -r requirements.txt
```

> **GPU-less machines** — install the CPU-only PyTorch build first to avoid a
> 2 GB GPU wheel download:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in OPENROUTER_API_KEY, PINECONE_API_KEY
```

### 3. Create the Pinecone index

Log into [app.pinecone.io](https://app.pinecone.io), click **Create Index**, and use
these settings:

| Setting | Value |
|---|---|
| Index name | `space-research` |
| Dimensions | `384` |
| Metric | `cosine` |
| Deployment | Serverless (free tier) |

Or via the Pinecone Python SDK:

```python
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="YOUR_PINECONE_API_KEY")
pc.create_index(
    name="space-research",
    dimension=384,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)
```

### 4. Run the API

```bash
cd backend && uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Run the tests

```bash
cd backend && pytest tests/ -v
```

---

## Example API Calls

### Ingest a paper

Download a sample arXiv PDF first:

```bash
# James Webb Space Telescope overview paper
curl -L "https://arxiv.org/pdf/2207.07101" -o jwst_overview.pdf
```

Then ingest it:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"pdf_path": "jwst_overview.pdf"}'
```

Expected response:

```json
{
  "chunks_indexed": 142,
  "paper_title": "The James Webb Space Telescope Mission",
  "authors": "Gardner, J.P. et al.",
  "year": "2022"
}
```

### Query with streaming

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the primary scientific goals of JWST?", "top_k": 5}' \
  --no-buffer
```

### Health check

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "pinecone": "connected", "openrouter": "reachable"}
```

---

## Sample Output

```
data: The James Webb Space Telescope has four primary scientific goals [SOURCE_1].
data:  First, it aims to observe the formation of the first stars and galaxies
data:  after the Big Bang [SOURCE_1]. Second, JWST will study the assembly of
data:  galaxies and the role of dark matter [SOURCE_2]. Third, it targets star
data:  formation and protoplanetary disks [SOURCE_3]. Finally, JWST will
data:  characterise exoplanet atmospheres through transmission spectroscopy [SOURCE_1].

data: {"citations": [
  {"id": "SOURCE_1", "title": "The James Webb Space Telescope Mission",
   "authors": "Gardner, J.P. et al.", "year": "2022", "page": 3},
  {"id": "SOURCE_2", "title": "The James Webb Space Telescope Mission",
   "authors": "Gardner, J.P. et al.", "year": "2022", "page": 7},
  {"id": "SOURCE_3", "title": "The James Webb Space Telescope Mission",
   "authors": "Gardner, J.P. et al.", "year": "2022", "page": 11}
]}
```

---

## Swapping the LLM Model

The model is fully configurable via the `OPENROUTER_MODEL` environment variable —
no code changes required:

```bash
# In .env or shell
OPENROUTER_MODEL=mistralai/mistral-7b-instruct:free
OPENROUTER_MODEL=google/gemma-2-9b-it:free
OPENROUTER_MODEL=meta-llama/llama-3.1-8b-instruct:free   # default
```

All models are free-tier on [openrouter.ai](https://openrouter.ai).  Paid models
(e.g. `openai/gpt-4o`) work without any other changes.

---

## Project Structure

```
├── backend/
│   ├── ingestion/
│   │   ├── loader.py        # PDF → page dicts with metadata
│   │   ├── chunker.py       # Recursive splitting, 512 tokens, 50 overlap
│   │   └── embedder.py      # Local ST embed + Pinecone upsert (batch 100)
│   ├── retrieval/
│   │   ├── hybrid_search.py # BM25 + Pinecone dense + RRF fusion
│   │   └── reranker.py      # CrossEncoder reranking, top-20 → top-5
│   ├── generation/
│   │   ├── prompt.py        # System/user prompt with [SOURCE_N] injection
│   │   └── generator.py     # OpenRouter streaming + citation extraction
│   ├── api/
│   │   └── main.py          # FastAPI: /ingest, /query, /health
│   ├── tests/               # pytest unit tests (all external APIs mocked)
│   ├── config.py            # All env vars and constants
│   ├── requirements.txt
│   └── .env.example
├── frontend/                # Frontend application (coming soon)
├── .gitignore
└── README.md
```
