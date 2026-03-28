"""Prompt construction for the RAG generation step."""

from typing import Any

SYSTEM_PROMPT = (
    "You are a research assistant specializing in space science. Answer the question "
    "using ONLY the provided context. For every fact you state, cite the source using "
    "the tag [SOURCE_N] inline. If the answer is not in the context, say "
    "'I could not find this in the provided papers.' Be concise and precise."
)


def build_user_prompt(chunks: list[dict[str, Any]], question: str) -> str:
    """Build the user-turn prompt by injecting retrieved chunks with citation tags.

    Each chunk is prefixed with a [SOURCE_N] label and a brief attribution
    so the model knows which paper and page number to cite.

    Args:
        chunks: Ordered list of reranked chunk dicts.  Each must contain at
            least ``"text"``, ``"paper_title"``, and ``"page_number"``.
        question: The user's original question.

    Returns:
        Formatted prompt string ready to send as the user message.
    """
    context_parts: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        title = chunk.get("paper_title", "Unknown")
        page = chunk.get("page_number", "?")
        text = chunk.get("text", "").strip()
        context_parts.append(f"[SOURCE_{i}] {text} (from: {title}, p.{page})")

    context_block = "\n\n".join(context_parts)
    return f"{context_block}\n\nQuestion: {question}"


def get_messages(
    chunks: list[dict[str, Any]], question: str
) -> list[dict[str, str]]:
    """Build the full messages list for the chat completions API.

    Args:
        chunks: Reranked chunk dicts to inject as context.
        question: The user's question.

    Returns:
        List of ``{"role": ..., "content": ...}`` dicts.
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(chunks, question)},
    ]
