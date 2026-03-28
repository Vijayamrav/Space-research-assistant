"""Embedding and Pinecone upsert for document chunks."""

from pathlib import Path
from typing import Any

import structlog
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

import config

logger = structlog.get_logger(__name__)

BATCH_SIZE = 100  # chunks per encoding call

# Module-level model instance — loaded once, reused across calls.
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Return the shared SentenceTransformer model, loading it on first call."""
    global _model
    if _model is None:
        logger.info("embedding_model_loading", model=config.EMBEDDING_MODEL)
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
        logger.info("embedding_model_ready", model=config.EMBEDDING_MODEL)
    return _model


async def embed_and_upsert(chunks: list[dict[str, Any]]) -> int:
    """Embed chunks locally with SentenceTransformer and upsert vectors to Pinecone.

    Processes chunks in batches of :data:`BATCH_SIZE`. Each vector is stored
    with its full metadata so that the retrieval layer can reconstruct results
    without additional lookups.

    Args:
        chunks: List of chunk dicts from :func:`ingestion.chunker.chunk_pages`.

    Returns:
        Total number of vectors successfully upserted.

    Raises:
        Exception: Propagates any Pinecone errors to the caller.
    """
    model = _get_model()
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    index = pc.Index(config.PINECONE_INDEX_NAME)

    total_upserted = 0

    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[batch_start : batch_start + BATCH_SIZE]
        texts = [c["text"] for c in batch]

        embeddings: list[list[float]] = model.encode(texts).tolist()

        vectors = []
        for j, embedding in enumerate(embeddings):
            chunk = batch[j]
            source_stem = Path(chunk["source_file"]).stem
            vector_id = f"{source_stem}_{chunk['chunk_index']}"

            metadata: dict[str, Any] = {
                "text": chunk["text"],
                "paper_title": chunk.get("paper_title", ""),
                "authors": chunk.get("authors", ""),
                "year": str(chunk.get("year", "")),
                "page_number": int(chunk.get("page_number", 0)),
                "section_header": chunk.get("section_header", ""),
                "chunk_index": int(chunk.get("chunk_index", 0)),
                "source_file": chunk.get("source_file", ""),
            }

            vectors.append(
                {
                    "id": vector_id,
                    "values": embedding,
                    "metadata": metadata,
                }
            )

        index.upsert(vectors=vectors)
        total_upserted += len(vectors)

        logger.info(
            "batch_upserted",
            batch_number=batch_start // BATCH_SIZE + 1,
            batch_size=len(vectors),
            cumulative=total_upserted,
        )

    logger.info(
        "embed_upsert_complete",
        total_vectors=total_upserted,
        index=config.PINECONE_INDEX_NAME,
    )
    return total_upserted
