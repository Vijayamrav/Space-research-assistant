"""Unit tests for the ingestion pipeline (loader → chunker → embedder)."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_pages() -> list[dict[str, Any]]:
    """Return two synthetic page dicts that mimic loader output."""
    return [
        {
            "text": "The Milky Way galaxy contains approximately 200 to 400 billion stars. "
            "Observations by the Gaia satellite have refined stellar count estimates. "
            "Dark matter constitutes roughly 85 percent of the total mass.",
            "page_number": 1,
            "section_header": "Introduction",
            "source_file": "milky_way.pdf",
            "paper_title": "A Survey of the Milky Way",
            "authors": "Smith, J. and Doe, A.",
            "year": "2023",
        },
        {
            "text": "Black holes are regions of spacetime where gravity is so strong that "
            "nothing, not even light, can escape. Stellar-mass black holes form from "
            "the remnants of massive stars after supernova explosions.",
            "page_number": 2,
            "section_header": "Black Holes",
            "source_file": "milky_way.pdf",
            "paper_title": "A Survey of the Milky Way",
            "authors": "Smith, J. and Doe, A.",
            "year": "2023",
        },
    ]


# ---------------------------------------------------------------------------
# Loader tests
# ---------------------------------------------------------------------------


class TestPDFLoader:
    """Tests for :func:`ingestion.loader.load_pdf`."""

    def test_raises_for_missing_file(self, tmp_path: Path) -> None:
        """load_pdf must raise FileNotFoundError for a non-existent path."""
        from ingestion.loader import load_pdf

        with pytest.raises(FileNotFoundError, match="PDF not found"):
            load_pdf(str(tmp_path / "nonexistent.pdf"))

    @patch("ingestion.loader.fitz.open")
    def test_returns_list_of_page_dicts(
        self, mock_fitz_open: MagicMock, tmp_path: Path
    ) -> None:
        """load_pdf should return a non-empty list of dicts with required keys."""
        dummy_pdf = tmp_path / "test.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4 fake")

        page1_text = (
            "Stellar Populations in Nearby Galaxies\n"
            "Jane Doe, John Smith\n"
            "Published 2022 in ApJ\n"
            "We study stellar populations using photometry."
        )
        page2_text = "Further analysis shows red giant branch stars dominate."

        mock_page1 = MagicMock()
        mock_page1.get_text.return_value = page1_text
        mock_page2 = MagicMock()
        mock_page2.get_text.return_value = page2_text

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=2)
        mock_doc.__getitem__ = MagicMock(
            side_effect=lambda i: [mock_page1, mock_page2][i]
        )
        mock_fitz_open.return_value = mock_doc

        from ingestion.loader import load_pdf

        pages = load_pdf(str(dummy_pdf))

        assert isinstance(pages, list)
        assert len(pages) == 2

        required_keys = {
            "text",
            "page_number",
            "section_header",
            "source_file",
            "paper_title",
            "authors",
            "year",
        }
        for page in pages:
            assert required_keys.issubset(page.keys()), (
                f"Missing keys: {required_keys - page.keys()}"
            )

    @patch("ingestion.loader.fitz.open")
    def test_skips_references_section(
        self, mock_fitz_open: MagicMock, tmp_path: Path
    ) -> None:
        """Pages whose first lines match a references header must be excluded."""
        dummy_pdf = tmp_path / "test.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4 fake")

        mock_page_content = MagicMock()
        mock_page_content.get_text.return_value = (
            "Introduction\nThis paper investigates exoplanets."
        )
        mock_page_refs = MagicMock()
        mock_page_refs.get_text.return_value = (
            "References\n[1] Smith 2020\n[2] Jones 2019"
        )

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=2)
        mock_doc.__getitem__ = MagicMock(
            side_effect=lambda i: [mock_page_content, mock_page_refs][i]
        )
        mock_fitz_open.return_value = mock_doc

        from ingestion.loader import load_pdf

        pages = load_pdf(str(dummy_pdf))

        assert len(pages) == 1
        assert "References" not in pages[0]["text"]

    @patch("ingestion.loader.fitz.open")
    def test_year_extracted_from_first_page(
        self, mock_fitz_open: MagicMock, tmp_path: Path
    ) -> None:
        """A 4-digit year should be parsed from the first 500 chars."""
        dummy_pdf = tmp_path / "test.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4 fake")

        mock_page = MagicMock()
        mock_page.get_text.return_value = (
            "Observation of Fast Radio Bursts\nA. Astronomer\n"
            "Received 2024 March 15\nWe report new observations."
        )

        mock_doc = MagicMock()
        mock_doc.__len__ = MagicMock(return_value=1)
        mock_doc.__getitem__ = MagicMock(return_value=mock_page)
        mock_fitz_open.return_value = mock_doc

        from ingestion.loader import load_pdf

        pages = load_pdf(str(dummy_pdf))

        assert pages[0]["year"] == "2024"


# ---------------------------------------------------------------------------
# Chunker tests
# ---------------------------------------------------------------------------


class TestChunker:
    """Tests for :func:`ingestion.chunker.chunk_pages`."""

    def test_produces_chunks_from_pages(
        self, sample_pages: list[dict[str, Any]]
    ) -> None:
        """chunk_pages must return at least as many chunks as input pages."""
        from ingestion.chunker import chunk_pages

        chunks = chunk_pages(sample_pages)

        assert isinstance(chunks, list)
        assert len(chunks) >= len(sample_pages)

    def test_chunk_index_is_globally_unique(
        self, sample_pages: list[dict[str, Any]]
    ) -> None:
        """Every chunk must have a unique, monotonically increasing chunk_index."""
        from ingestion.chunker import chunk_pages

        chunks = chunk_pages(sample_pages)
        indices = [c["chunk_index"] for c in chunks]

        assert indices == list(range(len(chunks)))

    def test_metadata_preserved_through_chunking(
        self, sample_pages: list[dict[str, Any]]
    ) -> None:
        """All source-page metadata keys must survive into each chunk."""
        from ingestion.chunker import chunk_pages

        chunks = chunk_pages(sample_pages)
        metadata_keys = {
            "page_number",
            "section_header",
            "source_file",
            "paper_title",
            "authors",
            "year",
            "chunk_index",
            "text",
        }
        for chunk in chunks:
            assert metadata_keys.issubset(chunk.keys())

    def test_chunk_text_does_not_exceed_size_limit(
        self, sample_pages: list[dict[str, Any]]
    ) -> None:
        """No chunk should exceed CHUNK_SIZE characters (with a small margin for overlap)."""
        from config import CHUNK_SIZE
        from ingestion.chunker import chunk_pages

        chunks = chunk_pages(sample_pages)
        # Allow a small margin because the splitter respects word boundaries
        for chunk in chunks:
            assert len(chunk["text"]) <= CHUNK_SIZE * 1.5, (
                f"Chunk too large: {len(chunk['text'])} chars"
            )

    def test_empty_pages_returns_empty_list(self) -> None:
        """chunk_pages([]) must return an empty list without error."""
        from ingestion.chunker import chunk_pages

        assert chunk_pages([]) == []


# ---------------------------------------------------------------------------
# Embedder tests (mocked)
# ---------------------------------------------------------------------------


class TestEmbedder:
    """Tests for :func:`ingestion.embedder.embed_and_upsert` (mocked APIs)."""

    @pytest.mark.asyncio
    @patch("ingestion.embedder.Pinecone")
    @patch("ingestion.embedder.AsyncOpenAI")
    async def test_returns_correct_upsert_count(
        self,
        mock_openai_cls: MagicMock,
        mock_pinecone_cls: MagicMock,
    ) -> None:
        """embed_and_upsert must return the number of vectors upserted."""
        # Mock OpenAI embeddings response
        mock_embedding = MagicMock()
        mock_embedding.embedding = [0.1] * 1536
        mock_embed_response = MagicMock()
        mock_embed_response.data = [mock_embedding, mock_embedding]

        mock_openai = AsyncMock()
        mock_openai.embeddings.create = AsyncMock(return_value=mock_embed_response)
        mock_openai_cls.return_value = mock_openai

        # Mock Pinecone index
        mock_index = MagicMock()
        mock_index.upsert = MagicMock()
        mock_pinecone = MagicMock()
        mock_pinecone.Index.return_value = mock_index
        mock_pinecone_cls.return_value = mock_pinecone

        from ingestion.embedder import embed_and_upsert

        chunks = [
            {
                "text": f"chunk text {i}",
                "chunk_index": i,
                "source_file": "paper.pdf",
                "paper_title": "Test Paper",
                "authors": "A. Author",
                "year": "2023",
                "page_number": 1,
                "section_header": "",
            }
            for i in range(2)
        ]

        count = await embed_and_upsert(chunks)

        assert count == 2
        mock_index.upsert.assert_called_once()
