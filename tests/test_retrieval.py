"""Unit tests for hybrid search (RRF fusion) and cross-encoder reranking."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# HybridSearcher — RRF fusion logic
# ---------------------------------------------------------------------------


class TestRRFFusion:
    """Tests for :meth:`retrieval.hybrid_search.HybridSearcher._reciprocal_rank_fusion`."""

    @pytest.fixture()
    def searcher(self) -> Any:
        """Return a HybridSearcher with mocked external clients."""
        with (
            patch("retrieval.hybrid_search.AsyncOpenAI"),
            patch("retrieval.hybrid_search.Pinecone"),
        ):
            from retrieval.hybrid_search import HybridSearcher

            return HybridSearcher()

    def _make_hit(self, source: str, idx: int, text: str) -> dict[str, Any]:
        return {"source_file": source, "chunk_index": idx, "text": text}

    def test_rrf_combines_both_lists(self, searcher: Any) -> None:
        """Results appearing in both lists should have higher scores than single-list results."""
        dense_hits = [
            (self._make_hit("a.pdf", 0, "chunk A"), 0.95),
            (self._make_hit("b.pdf", 0, "chunk B"), 0.80),
            (self._make_hit("c.pdf", 0, "chunk C"), 0.70),
        ]
        bm25_hits = [
            (self._make_hit("b.pdf", 0, "chunk B"), 18.0),  # B appears in both
            (self._make_hit("c.pdf", 0, "chunk C"), 12.0),  # C appears in both
            (self._make_hit("d.pdf", 0, "chunk D"), 8.0),
        ]

        results = searcher._reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=4)

        result_texts = [r["text"] for r in results]
        # B and C appear in both lists → higher combined RRF score than A or D
        assert result_texts.index("chunk B") < result_texts.index("chunk A")
        assert result_texts.index("chunk C") < result_texts.index("chunk A")

    def test_rrf_score_formula(self, searcher: Any) -> None:
        """RRF score for a rank-0 hit should equal 1 / (0 + 60) ≈ 0.01667."""
        dense_hits = [(self._make_hit("x.pdf", 0, "only result"), 1.0)]
        bm25_hits: list = []

        results = searcher._reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=1)

        expected_score = 1.0 / (0 + 60)
        assert abs(results[0]["rrf_score"] - expected_score) < 1e-9

    def test_top_k_limits_results(self, searcher: Any) -> None:
        """_reciprocal_rank_fusion must return at most top_k results."""
        dense_hits = [(self._make_hit("f.pdf", i, f"chunk {i}"), 1.0 - i * 0.1) for i in range(10)]
        bm25_hits: list = []

        results = searcher._reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=3)

        assert len(results) == 3

    def test_empty_inputs_return_empty(self, searcher: Any) -> None:
        """Empty hit lists should produce an empty result."""
        results = searcher._reciprocal_rank_fusion([], [], top_k=5)
        assert results == []

    def test_rrf_score_attached_to_results(self, searcher: Any) -> None:
        """Every result dict must contain the rrf_score key."""
        dense_hits = [(self._make_hit("p.pdf", 0, "text"), 0.9)]
        results = searcher._reciprocal_rank_fusion(dense_hits, [], top_k=1)
        assert "rrf_score" in results[0]

    def test_deduplicates_identical_chunks(self, searcher: Any) -> None:
        """The same chunk appearing in both lists must not produce duplicate entries."""
        hit = (self._make_hit("q.pdf", 0, "shared chunk"), 0.9)
        results = searcher._reciprocal_rank_fusion([hit], [hit], top_k=5)
        assert len(results) == 1


# ---------------------------------------------------------------------------
# Reranker tests
# ---------------------------------------------------------------------------


class TestReranker:
    """Tests for :class:`retrieval.reranker.Reranker`."""

    @pytest.fixture()
    def reranker_with_mock_model(self) -> Any:
        """Return a Reranker whose CrossEncoder is fully mocked."""
        import numpy as np

        with patch("retrieval.reranker.CrossEncoder") as mock_cls:
            mock_model = MagicMock()
            # Six candidates → scores favouring index 0, 4, 2 as top-3
            mock_model.predict.return_value = np.array(
                [0.90, 0.20, 0.65, 0.10, 0.80, 0.40]
            )
            mock_cls.return_value = mock_model

            from retrieval.reranker import Reranker

            return Reranker()

    def test_returns_exactly_top_k(self, reranker_with_mock_model: Any) -> None:
        """rerank() must return exactly top_k results."""
        candidates = [
            {"text": f"passage {i}", "chunk_index": i} for i in range(6)
        ]
        results = reranker_with_mock_model.rerank("query", candidates, top_k=3)
        assert len(results) == 3

    def test_results_sorted_by_score_descending(
        self, reranker_with_mock_model: Any
    ) -> None:
        """Results must be sorted highest score first."""
        candidates = [
            {"text": f"passage {i}", "chunk_index": i} for i in range(6)
        ]
        results = reranker_with_mock_model.rerank("query", candidates, top_k=3)

        scores = [r["rerank_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_scores_are_correct(self, reranker_with_mock_model: Any) -> None:
        """The top-3 scores should correspond to indices 0 (0.90), 4 (0.80), 2 (0.65)."""
        candidates = [
            {"text": f"passage {i}", "chunk_index": i} for i in range(6)
        ]
        results = reranker_with_mock_model.rerank("query", candidates, top_k=3)

        assert abs(results[0]["rerank_score"] - 0.90) < 1e-4
        assert abs(results[1]["rerank_score"] - 0.80) < 1e-4
        assert abs(results[2]["rerank_score"] - 0.65) < 1e-4

    def test_rerank_score_key_added(self, reranker_with_mock_model: Any) -> None:
        """Every returned candidate must have a rerank_score key."""
        candidates = [{"text": "text", "chunk_index": 0}]

        import numpy as np

        reranker_with_mock_model._model.predict.return_value = np.array([0.5])
        results = reranker_with_mock_model.rerank("query", candidates, top_k=1)

        assert "rerank_score" in results[0]

    def test_empty_candidates_returns_empty(
        self, reranker_with_mock_model: Any
    ) -> None:
        """An empty candidate list must return an empty list without error."""
        results = reranker_with_mock_model.rerank("query", [], top_k=5)
        assert results == []

    def test_top_k_larger_than_candidates(
        self, reranker_with_mock_model: Any
    ) -> None:
        """If top_k > len(candidates), return all candidates sorted."""
        import numpy as np

        candidates = [{"text": f"text {i}", "chunk_index": i} for i in range(3)]
        reranker_with_mock_model._model.predict.return_value = np.array(
            [0.3, 0.9, 0.6]
        )
        results = reranker_with_mock_model.rerank("query", candidates, top_k=10)
        assert len(results) == 3
