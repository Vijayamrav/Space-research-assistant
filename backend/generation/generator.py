"""OpenRouter streaming generation with inline citation extraction."""

import json
import re
from collections.abc import AsyncGenerator
from typing import Any

import structlog
from openai import AsyncOpenAI

from config import OPENROUTER_API_KEY, OPENROUTER_MODEL
from generation.prompt import get_messages

logger = structlog.get_logger(__name__)

# Separate client pointing at OpenRouter — never reuse the embeddings client.
openrouter_client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    default_headers={
        "HTTP-Referer": "https://github.com/vijayvarma02/space-rag",
        "X-Title": "Space Research RAG",
    },
)

_SOURCE_PATTERN = re.compile(r"\[SOURCE_(\d+)\]")


async def stream_answer(
    question: str,
    chunks: list[dict[str, Any]],
) -> AsyncGenerator[str, None]:
    """Stream an answer from OpenRouter and yield SSE-formatted data lines.

    Streams text deltas as they arrive, then appends a final JSON line
    containing resolved citations for every [SOURCE_N] tag found in the
    complete response.

    Yields:
        SSE lines of the form ``"data: <content>\\n\\n"``.
        The last yielded line is ``"data: {"citations": [...]}\\n\\n"``.

    Args:
        question: The user's query.
        chunks: Top-k reranked chunk dicts used as context.
    """
    messages = get_messages(chunks, question)
    accumulated: list[str] = []

    stream = await openrouter_client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=messages,
        stream=True,
        temperature=0.1,
        max_tokens=1024,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content or "" if chunk.choices else ""
        if delta:
            accumulated.append(delta)
            yield f"data: {delta}\n\n"

    full_response = "".join(accumulated)
    citations = _extract_citations(full_response, chunks)

    citation_payload = json.dumps({"citations": citations})
    yield f"data: {citation_payload}\n\n"

    logger.info(
        "generation_complete",
        model=OPENROUTER_MODEL,
        response_chars=len(full_response),
        citations_found=len(citations),
    )


def _extract_citations(
    text: str, chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Parse all [SOURCE_N] tags from the response and map them to metadata.

    Deduplicates repeated references to the same source.

    Args:
        text: The complete generated response text.
        chunks: The ordered list of context chunks (1-indexed in the prompt).

    Returns:
        List of citation dicts with keys: id, title, authors, year, page.
    """
    seen: set[str] = set()
    citations: list[dict[str, Any]] = []

    for match in _SOURCE_PATTERN.finditer(text):
        source_num = int(match.group(1))
        source_id = f"SOURCE_{source_num}"

        if source_id in seen:
            continue
        seen.add(source_id)

        chunk_idx = source_num - 1  # prompt is 1-indexed
        if 0 <= chunk_idx < len(chunks):
            c = chunks[chunk_idx]
            citations.append(
                {
                    "id": source_id,
                    "title": c.get("paper_title", "Unknown"),
                    "authors": c.get("authors", "Unknown"),
                    "year": c.get("year", "Unknown"),
                    "page": c.get("page_number", 0),
                }
            )

    return citations
