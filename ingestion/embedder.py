"""Embedding and Pinecone upsert for document chunks."""

from pathlib import Path
from typing import Any

import structlog
from openai import AsyncOpenAI
from pinecone import Pinecone

from config import (
    OPENAI_API_KEY,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
)

logger = structlog.get_logger(__name__)

EMBED_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100  # chunks per OpenAI API call


async def embed_and_upsert(chunks: list[dict[str, Any]]) -> int:
    """Embed chunks with OpenAI and upsert vectors to Pinecone.

    Processes chunks in batches of :data:`BATCH_SIZE` to stay within
    OpenAI rate limits. Each vector is stored with its full metadata
    so that the retrieval layer can reconstruct results without
    additional lookups.

    Args:
        chunks: List of chunk dicts from :func:`ingestion.chunker.chunk_pages`.

    Returns:
        Total number of vectors successfully upserted.

    Raises:
        Exception: Propagates any OpenAI or Pinecone errors to the caller.
    """
    openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)

    total_upserted = 0

    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[batch_start : batch_start + BATCH_SIZE]
        texts = [c["text"] for c in batch]

        response = await openai_client.embeddings.create(
            model=EMBED_MODEL,
            input=texts,
        )

        vectors = []
        for j, embedding_obj in enumerate(response.data):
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
                    "values": embedding_obj.embedding,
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
        index=PINECONE_INDEX_NAME,
    )
    return total_upserted
