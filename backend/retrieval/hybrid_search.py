"""Hybrid retrieval: Pinecone dense search + BM25 sparse search fused with RRF."""

from typing import Any

import structlog
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config

logger = structlog.get_logger(__name__)

RRF_K = 60  # rank-smoothing constant from the original RRF paper
PINECONE_INIT_TOP_K = 10_000  # max vectors to load for BM25 corpus on startup

# Module-level model instance — shared with embedder to avoid double-loading.
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Return the shared SentenceTransformer model, loading it on first call."""
    global _model
    if _model is None:
        logger.info("embedding_model_loading", model=config.EMBEDDING_MODEL)
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
        logger.info("embedding_model_ready", model=config.EMBEDDING_MODEL)
    return _model


class HybridSearcher:
    """Combines Pinecone dense retrieval with in-memory BM25 sparse retrieval.

    On initialisation, all stored chunk texts are fetched from Pinecone and
    loaded into a :class:`rank_bm25.BM25Okapi` index.  At query time the two
    ranked lists are fused with Reciprocal Rank Fusion (RRF).
    """

    def __init__(self) -> None:
        """Instantiate clients; call :meth:`initialize` before searching."""
        self._pc = Pinecone(api_key=config.PINECONE_API_KEY)
        self._index = self._pc.Index(config.PINECONE_INDEX_NAME)
        self._bm25: BM25Okapi | None = None
        self._corpus_metadata: list[dict[str, Any]] = []

    async def initialize(self) -> None:
        """Fetch all stored chunks from Pinecone and build the BM25 index.

        Must be called once before :meth:`search` is used.  Safe to call
        again to refresh the index after new documents are ingested.
        """
        logger.info("bm25_index_initializing", index=config.PINECONE_INDEX_NAME)

        try:
            # Query with a zero vector to enumerate stored texts.
            # Pinecone supports up to 10 000 results per query.
            dummy_vector = [0.0] * config.PINECONE_DIMENSION
            results = self._index.query(
                vector=dummy_vector,
                top_k=PINECONE_INIT_TOP_K,
                include_metadata=True,
            )
            self._corpus_metadata = [
                m.metadata for m in results.matches if m.metadata and m.metadata.get("text")
            ]
        except Exception as exc:
            logger.warning("bm25_corpus_load_failed", error=str(exc))
            self._corpus_metadata = []

        if self._corpus_metadata:
            tokenized_corpus = [doc["text"].split() for doc in self._corpus_metadata]
            self._bm25 = BM25Okapi(tokenized_corpus)
            logger.info("bm25_index_ready", corpus_size=len(self._corpus_metadata))
        else:
            self._bm25 = None
            logger.warning("bm25_index_empty_corpus")

    async def search(self, query: str, top_k: int = config.TOP_K_RETRIEVAL) -> list[dict[str, Any]]:
        """Run hybrid search and return RRF-fused results.

        Args:
            query: Natural-language query string.
            top_k: Number of candidates to retrieve from each method before fusion.

        Returns:
            List of metadata dicts sorted by descending RRF score.  Each dict
            contains all Pinecone metadata fields plus ``rrf_score``.
        """
        # 1. Embed the query locally
        model = _get_model()
        query_vector: list[float] = model.encode([query]).tolist()[0]

        # 2. Dense retrieval via Pinecone
        dense_response = self._index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
        )
        dense_hits: list[tuple[dict[str, Any], float]] = [
            (match.metadata, match.score)
            for match in dense_response.matches
            if match.metadata
        ]

        # 3. Sparse retrieval via BM25
        bm25_hits = self._bm25_search(query, top_k)

        # 4. Fuse with RRF
        fused = self._reciprocal_rank_fusion(dense_hits, bm25_hits, top_k)

        logger.info(
            "hybrid_search_complete",
            query_preview=query[:60],
            dense_hits=len(dense_hits),
            bm25_hits=len(bm25_hits),
            fused_results=len(fused),
        )
        return fused

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _bm25_search(
        self, query: str, top_k: int
    ) -> list[tuple[dict[str, Any], float]]:
        """Return top-k BM25 hits as (metadata, score) tuples."""
        if self._bm25 is None or not self._corpus_metadata:
            return []

        tokenized_query = query.split()
        scores = self._bm25.get_scores(tokenized_query)

        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        return [(self._corpus_metadata[i], float(scores[i])) for i in top_indices]

    def _reciprocal_rank_fusion(
        self,
        dense_hits: list[tuple[dict[str, Any], float]],
        bm25_hits: list[tuple[dict[str, Any], float]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Combine two ranked lists with Reciprocal Rank Fusion.

        RRF score formula:  ``score = Σ 1 / (rank + k)``  where *k* = 60.
        Results that appear in both lists receive contributions from each.

        Args:
            dense_hits: (metadata, score) pairs from Pinecone, ranked 0…n.
            bm25_hits: (metadata, score) pairs from BM25, ranked 0…m.
            top_k: Maximum number of results to return.

        Returns:
            Metadata dicts sorted by descending RRF score, at most *top_k*.
        """
        rrf_scores: dict[str, float] = {}
        metadata_map: dict[str, dict[str, Any]] = {}

        def _key(meta: dict[str, Any]) -> str:
            return f"{meta.get('source_file', '')}::{meta.get('chunk_index', '')}"

        for rank, (meta, _) in enumerate(dense_hits):
            k = _key(meta)
            rrf_scores[k] = rrf_scores.get(k, 0.0) + 1.0 / (rank + RRF_K)
            metadata_map[k] = meta

        for rank, (meta, _) in enumerate(bm25_hits):
            k = _key(meta)
            rrf_scores[k] = rrf_scores.get(k, 0.0) + 1.0 / (rank + RRF_K)
            metadata_map[k] = meta

        sorted_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)

        results: list[dict[str, Any]] = []
        for key in sorted_keys[:top_k]:
            entry = dict(metadata_map[key])
            entry["rrf_score"] = rrf_scores[key]
            results.append(entry)

        return results
