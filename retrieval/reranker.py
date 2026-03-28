"""Cross-encoder reranker using ms-marco-MiniLM-L-6-v2."""

import time
from typing import Any

import structlog
from sentence_transformers import CrossEncoder

from config import TOP_K_RERANK

logger = structlog.get_logger(__name__)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Reranks retrieval candidates using a cross-encoder model.

    The cross-encoder jointly encodes the (query, passage) pair and produces
    a relevance score that is far more accurate than bi-encoder cosine
    similarity, at the cost of higher latency.  Used on a small candidate
    set (≤ 20) so the overhead is acceptable.
    """

    def __init__(self) -> None:
        """Load the cross-encoder model from HuggingFace Hub."""
        logger.info("reranker_loading", model=RERANKER_MODEL)
        self._model = CrossEncoder(RERANKER_MODEL)
        logger.info("reranker_ready", model=RERANKER_MODEL)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = TOP_K_RERANK,
    ) -> list[dict[str, Any]]:
        """Score and sort candidates with the cross-encoder, return top-k.

        Each candidate dict is mutated in-place to add a ``rerank_score``
        key containing the raw cross-encoder logit.

        Args:
            query: The user's query string.
            candidates: List of chunk metadata dicts (must contain ``"text"``).
            top_k: Number of top-ranked results to return.

        Returns:
            Up to *top_k* candidate dicts sorted by descending rerank score.
        """
        if not candidates:
            return []

        t0 = time.perf_counter()

        pairs = [(query, c["text"]) for c in candidates]
        scores: list[float] = self._model.predict(pairs).tolist()

        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = score

        reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        top = reranked[:top_k]

        latency_ms = (time.perf_counter() - t0) * 1_000
        logger.info(
            "reranking_complete",
            candidates_in=len(candidates),
            top_k=top_k,
            latency_ms=round(latency_ms, 1),
            top_score=round(top[0]["rerank_score"], 4) if top else None,
        )
        return top
