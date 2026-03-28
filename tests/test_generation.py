"""Unit tests for prompt building and citation extraction."""

from typing import Any

import pytest


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_chunks() -> list[dict[str, Any]]:
    """Two synthetic chunk dicts with full metadata."""
    return [
        {
            "text": "The Milky Way contains 200–400 billion stars, confirmed by Gaia.",
            "paper_title": "Stellar Census of the Milky Way",
            "authors": "Smith, J.",
            "year": "2023",
            "page_number": 4,
            "chunk_index": 0,
            "source_file": "milky_way.pdf",
            "section_header": "Introduction",
        },
        {
            "text": "Neutron stars are formed in Type II supernova explosions.",
            "paper_title": "Compact Objects Review",
            "authors": "Doe, A. and Lee, B.",
            "year": "2021",
            "page_number": 12,
            "chunk_index": 1,
            "source_file": "compact_objects.pdf",
            "section_header": "Formation",
        },
    ]


# ---------------------------------------------------------------------------
# Prompt builder tests
# ---------------------------------------------------------------------------


class TestPromptBuilder:
    """Tests for :func:`generation.prompt.build_user_prompt` and related helpers."""

    def test_citation_tags_present(self, sample_chunks: list[dict[str, Any]]) -> None:
        """The user prompt must contain [SOURCE_1] and [SOURCE_2] tags."""
        from generation.prompt import build_user_prompt

        prompt = build_user_prompt(sample_chunks, "How many stars are in the Milky Way?")

        assert "[SOURCE_1]" in prompt
        assert "[SOURCE_2]" in prompt

    def test_chunk_text_included(self, sample_chunks: list[dict[str, Any]]) -> None:
        """The text of every chunk must appear verbatim in the prompt."""
        from generation.prompt import build_user_prompt

        prompt = build_user_prompt(sample_chunks, "Tell me about neutron stars.")

        for chunk in sample_chunks:
            assert chunk["text"] in prompt

    def test_attribution_line_included(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """Each source block must include the paper title and page number."""
        from generation.prompt import build_user_prompt

        prompt = build_user_prompt(sample_chunks, "Any question?")

        assert "Stellar Census of the Milky Way" in prompt
        assert "p.4" in prompt
        assert "Compact Objects Review" in prompt
        assert "p.12" in prompt

    def test_question_appended_at_end(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """The question must appear after all context blocks."""
        from generation.prompt import build_user_prompt

        question = "What is a neutron star?"
        prompt = build_user_prompt(sample_chunks, question)

        last_source_pos = prompt.rfind("[SOURCE_")
        question_pos = prompt.find(question)

        assert question_pos > last_source_pos, (
            "Question must appear after the last [SOURCE_N] block"
        )

    def test_question_label_present(self, sample_chunks: list[dict[str, Any]]) -> None:
        """The prompt must include the 'Question:' label."""
        from generation.prompt import build_user_prompt

        prompt = build_user_prompt(sample_chunks, "What is dark matter?")

        assert "Question: What is dark matter?" in prompt

    def test_empty_chunks_produces_minimal_prompt(self) -> None:
        """Empty chunk list should still produce a valid prompt with the question."""
        from generation.prompt import build_user_prompt

        prompt = build_user_prompt([], "Is Pluto a planet?")

        assert "Question: Is Pluto a planet?" in prompt

    def test_get_messages_structure(self, sample_chunks: list[dict[str, Any]]) -> None:
        """get_messages must return a list with system and user role dicts."""
        from generation.prompt import get_messages

        messages = get_messages(sample_chunks, "What is the Big Bang?")

        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert "space science" in messages[0]["content"]

    def test_system_prompt_contains_citation_instruction(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """The system prompt must instruct the model to use [SOURCE_N] tags."""
        from generation.prompt import SYSTEM_PROMPT

        assert "[SOURCE_N]" in SYSTEM_PROMPT
        assert "cite" in SYSTEM_PROMPT.lower()


# ---------------------------------------------------------------------------
# Citation extraction tests
# ---------------------------------------------------------------------------


class TestCitationExtractor:
    """Tests for :func:`generation.generator._extract_citations`."""

    def test_extracts_single_citation(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """A response with [SOURCE_1] must return one citation."""
        from generation.generator import _extract_citations

        response = "The galaxy has billions of stars [SOURCE_1]."
        citations = _extract_citations(response, sample_chunks)

        assert len(citations) == 1
        assert citations[0]["id"] == "SOURCE_1"
        assert citations[0]["title"] == "Stellar Census of the Milky Way"

    def test_extracts_multiple_citations(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """Multiple distinct [SOURCE_N] tags must each produce a citation."""
        from generation.generator import _extract_citations

        response = "Stars form [SOURCE_1]. Neutron stars arise from supernovae [SOURCE_2]."
        citations = _extract_citations(response, sample_chunks)

        assert len(citations) == 2
        ids = {c["id"] for c in citations}
        assert ids == {"SOURCE_1", "SOURCE_2"}

    def test_deduplicates_repeated_source(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """Repeated [SOURCE_1] tags must produce only one citation entry."""
        from generation.generator import _extract_citations

        response = "Stars [SOURCE_1] and more stars [SOURCE_1] and even more [SOURCE_1]."
        citations = _extract_citations(response, sample_chunks)

        assert len(citations) == 1
        assert citations[0]["id"] == "SOURCE_1"

    def test_citation_metadata_fields(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """Each citation dict must contain id, title, authors, year, page."""
        from generation.generator import _extract_citations

        response = "Compact objects [SOURCE_2] are fascinating."
        citations = _extract_citations(response, sample_chunks)

        assert len(citations) == 1
        c = citations[0]
        assert c["id"] == "SOURCE_2"
        assert c["title"] == "Compact Objects Review"
        assert c["authors"] == "Doe, A. and Lee, B."
        assert c["year"] == "2021"
        assert c["page"] == 12

    def test_no_citations_in_response(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """A response without any [SOURCE_N] tags must return an empty list."""
        from generation.generator import _extract_citations

        response = "I could not find this in the provided papers."
        citations = _extract_citations(response, sample_chunks)

        assert citations == []

    def test_out_of_range_source_ignored(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """[SOURCE_99] referencing a non-existent chunk must be silently skipped."""
        from generation.generator import _extract_citations

        response = "This references a missing source [SOURCE_99]."
        citations = _extract_citations(response, sample_chunks)

        assert citations == []

    def test_citation_order_matches_appearance(
        self, sample_chunks: list[dict[str, Any]]
    ) -> None:
        """Citations must appear in the order their tags first appear in the text."""
        from generation.generator import _extract_citations

        response = "First [SOURCE_2] then [SOURCE_1]."
        citations = _extract_citations(response, sample_chunks)

        assert citations[0]["id"] == "SOURCE_2"
        assert citations[1]["id"] == "SOURCE_1"
