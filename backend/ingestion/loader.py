"""PDF loading with text and metadata extraction using PyMuPDF."""

import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import structlog

logger = structlog.get_logger(__name__)

REFERENCES_HEADERS: set[str] = {"references", "bibliography", "works cited"}


def load_pdf(pdf_path: str) -> list[dict[str, Any]]:
    """Load a PDF and extract page text with metadata.

    Extracts text page-by-page, attempts to parse paper title, authors, and
    publication year from the first page. Skips content from the References /
    Bibliography section onward.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        List of page dicts, each containing: text, page_number,
        section_header, source_file, paper_title, authors, year.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(str(path))
    metadata = _extract_metadata(doc, path)

    pages: list[dict[str, Any]] = []
    skip_rest = False

    for page_num in range(len(doc)):
        if skip_rest:
            break

        page = doc[page_num]
        text: str = page.get_text()

        if not text.strip():
            continue

        # Detect references section start and stop processing
        if _is_references_page(text):
            logger.info("references_section_detected", page=page_num + 1, file=path.name)
            skip_rest = True
            continue

        section_header = _detect_section_header(text)

        pages.append(
            {
                "text": text,
                "page_number": page_num + 1,
                "section_header": section_header or "",
                "source_file": path.name,
                **metadata,
            }
        )

    doc.close()
    logger.info("pdf_loaded", file=path.name, pages_extracted=len(pages))
    return pages


def _extract_metadata(doc: fitz.Document, path: Path) -> dict[str, str]:
    """Extract paper title, authors, and year from the first page.

    Falls back to the filename stem if extraction fails.

    Args:
        doc: Open PyMuPDF Document object.
        path: Path to the PDF (used for fallback).

    Returns:
        Dict with keys: paper_title, authors, year.
    """
    if len(doc) == 0:
        return _fallback_metadata(path, reason="empty_document")

    first_page_text: str = doc[0].get_text()
    lines = [line.strip() for line in first_page_text.split("\n") if line.strip()]

    try:
        paper_title = lines[0] if lines else path.stem
        authors = lines[1] if len(lines) > 1 else "Unknown"

        # Search for a 4-digit year in the first 500 characters
        year_match = re.search(r"\b(19|20)\d{2}\b", first_page_text[:500])
        year = year_match.group(0) if year_match else "Unknown"

        if paper_title == path.stem:
            logger.warning(
                "metadata_fallback",
                file=path.name,
                reason="title_matched_filename",
            )

        return {"paper_title": paper_title, "authors": authors, "year": year}

    except Exception as exc:
        logger.warning("metadata_extraction_failed", file=path.name, error=str(exc))
        return _fallback_metadata(path, reason="exception")


def _fallback_metadata(path: Path, reason: str = "unknown") -> dict[str, str]:
    """Return filename-based fallback metadata."""
    logger.warning("metadata_fallback", file=path.name, reason=reason)
    return {"paper_title": path.stem, "authors": "Unknown", "year": "Unknown"}


def _is_references_page(text: str) -> bool:
    """Return True if this page begins the references section."""
    # Check the first 10 non-empty lines for a references header
    lines = [line.strip() for line in text.split("\n") if line.strip()][:10]
    for line in lines:
        if line.lower() in REFERENCES_HEADERS:
            return True
    return False


def _detect_section_header(text: str) -> str | None:
    """Detect the section header from the top of a page.

    Looks at the first five non-empty lines and returns the first one that
    looks like a heading (title-cased or all-uppercase, under 100 chars).

    Args:
        text: Raw page text.

    Returns:
        Section header string, or None if none detected.
    """
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    for line in lines[:5]:
        if len(line) < 100 and (line.istitle() or line.isupper()):
            return line
    return None
