"""Text chunking with metadata preservation using LangChain's RecursiveCharacterTextSplitter."""

from typing import Any

import structlog
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE

logger = structlog.get_logger(__name__)


def chunk_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split page texts into overlapping chunks, preserving all metadata.

    Uses LangChain's RecursiveCharacterTextSplitter with character-level
    size measurement. Each output chunk includes all metadata from its
    source page plus a globally unique ``chunk_index``.

    Args:
        pages: List of page dicts produced by :func:`ingestion.loader.load_pdf`.

    Returns:
        List of chunk dicts ready for embedding and upsert.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for page in pages:
        page_text: str = page["text"]
        split_texts = splitter.split_text(page_text)

        # Carry every field except "text" forward to each sub-chunk
        base_metadata = {k: v for k, v in page.items() if k != "text"}

        for text_fragment in split_texts:
            chunks.append(
                {
                    **base_metadata,
                    "text": text_fragment,
                    "chunk_index": chunk_index,
                }
            )
            chunk_index += 1

    logger.info(
        "chunking_complete",
        source_pages=len(pages),
        total_chunks=len(chunks),
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return chunks
