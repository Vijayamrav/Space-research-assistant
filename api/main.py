"""FastAPI application: /ingest, /query (streaming), and /health endpoints."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

import httpx
import structlog
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import (
    OPENROUTER_API_KEY,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    TOP_K_RERANK,
    configure_logging,
)
from generation.generator import stream_answer
from ingestion.chunker import chunk_pages
from ingestion.embedder import embed_and_upsert
from ingestion.loader import load_pdf
from retrieval.hybrid_search import HybridSearcher
from retrieval.reranker import Reranker

configure_logging()
logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Application-wide singletons (initialised in lifespan)
# ---------------------------------------------------------------------------
_searcher: HybridSearcher | None = None
_reranker: Reranker | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise retrieval components on startup, clean up on shutdown."""
    global _searcher, _reranker
    logger.info("api_startup_begin")
    _searcher = HybridSearcher()
    await _searcher.initialize()
    _reranker = Reranker()
    logger.info("api_startup_complete")
    yield
    logger.info("api_shutdown")


app = FastAPI(
    title="Space Research RAG",
    version="1.0.0",
    description="Production RAG pipeline for space science papers.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    """Request body for the /ingest endpoint."""

    pdf_path: str


class IngestResponse(BaseModel):
    """Response body for a successful ingestion."""

    chunks_indexed: int
    paper_title: str
    authors: str
    year: str


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str
    top_k: int = TOP_K_RERANK


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/ingest", response_model=IngestResponse, status_code=200)
async def ingest(request: IngestRequest) -> dict[str, Any]:
    """Ingest a PDF file: parse → chunk → embed → upsert to Pinecone.

    Args:
        request: ``{"pdf_path": "<absolute or relative path to PDF>"}``

    Returns:
        Number of chunks indexed and paper metadata.

    Raises:
        HTTPException 400: File not found.
        HTTPException 500: Pinecone upsert or processing failure.
    """
    pdf_path = Path(request.pdf_path)

    if not pdf_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"File not found: {request.pdf_path}",
        )

    try:
        pages = load_pdf(str(pdf_path))
        chunks = chunk_pages(pages)
        count = await embed_and_upsert(chunks)

        # Refresh the BM25 corpus after new documents are added
        if _searcher is not None:
            await _searcher.initialize()

        first = chunks[0] if chunks else {}
        result = {
            "chunks_indexed": count,
            "paper_title": first.get("paper_title", "Unknown"),
            "authors": first.get("authors", "Unknown"),
            "year": first.get("year", "Unknown"),
        }
        logger.info("ingest_success", **result)
        return result

    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("ingest_failed", error=str(exc), path=str(pdf_path))
        raise HTTPException(
            status_code=500,
            detail=f"Ingestion failed: {exc}",
        ) from exc


@app.post("/query")
async def query(request: QueryRequest) -> StreamingResponse:
    """Query the RAG pipeline; returns a streaming SSE response.

    Stream format::

        data: <answer text delta>\\n\\n   (repeated for each LLM token)
        data: {"citations": [...]}\\n\\n  (final line)

    Args:
        request: ``{"question": "...", "top_k": 5}``

    Raises:
        HTTPException 400: Empty question.
        HTTPException 503: Retrieval components not ready or OpenRouter unreachable.
        HTTPException 500: Unexpected internal error.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if _searcher is None or _reranker is None:
        raise HTTPException(
            status_code=503,
            detail="Retrieval components are not initialised yet. Retry shortly.",
        )

    try:
        candidates = await _searcher.search(request.question)
        top_chunks = _reranker.rerank(request.question, candidates, top_k=request.top_k)

        logger.info(
            "query_dispatched",
            question_preview=request.question[:60],
            candidates=len(candidates),
            top_k=request.top_k,
        )

        return StreamingResponse(
            stream_answer(request.question, top_chunks),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail="OpenRouter is unreachable. Check your network or API key.",
        ) from exc
    except Exception as exc:
        logger.error("query_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc


@app.get("/health")
async def health() -> dict[str, str]:
    """Return service health status including Pinecone and OpenRouter reachability.

    Returns:
        ``{"status": "ok", "pinecone": "connected"|"disconnected",
           "openrouter": "reachable"|"unreachable"}``
    """
    from pinecone import Pinecone  # local import to avoid startup cost

    # --- Pinecone ---
    pinecone_status = "disconnected"
    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        pc.Index(PINECONE_INDEX_NAME).describe_index_stats()
        pinecone_status = "connected"
    except Exception as exc:
        logger.warning("health_pinecone_fail", error=str(exc))

    # --- OpenRouter ---
    openrouter_status = "unreachable"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
            )
            if resp.status_code < 500:
                openrouter_status = "reachable"
    except Exception as exc:
        logger.warning("health_openrouter_fail", error=str(exc))

    return {
        "status": "ok",
        "pinecone": pinecone_status,
        "openrouter": openrouter_status,
    }
