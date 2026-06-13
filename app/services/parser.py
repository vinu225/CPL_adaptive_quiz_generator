"""
PDF and text file parser with a three-tier extraction strategy.

Extraction pipeline (each tier is tried in order until text is found):
  1. PyMuPDF (fitz)  – fastest, handles the widest range of digital PDFs.
  2. pypdf            – good secondary fallback for simple PDFs.
  3. pdfplumber       – best for table-heavy / layout-complex PDFs.

If all three tiers fail for a page, a warning is emitted.
"""

from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import UploadFile

logger = logging.getLogger(__name__)

# Minimum characters per page to consider extraction successful
_MIN_CHARS_PER_PAGE = 30


async def extract_text(file: UploadFile) -> tuple[str, list[str]]:
    """
    Extract text from an uploaded file.

    Parameters
    ----------
    file : UploadFile
        The uploaded file (PDF or plain text).

    Returns
    -------
    tuple[str, list[str]]
        (full_text, list_of_warnings)
    """
    filename = file.filename or "unknown"
    content = await file.read()
    # Reset file position in case it's needed again
    await file.seek(0)

    logger.info("Parser received file '%s' (%d bytes)", filename, len(content))

    if filename.lower().endswith(".pdf"):
        return _extract_pdf(content, filename)

    # Default: treat as plain text
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    return text.strip(), []


# ── Main PDF extraction orchestrator ─────────────────────────────────────────

def _extract_pdf(raw_bytes: bytes, filename: str) -> tuple[str, list[str]]:
    """
    Three-tier PDF extraction: PyMuPDF → pypdf → pdfplumber.
    """
    warnings: list[str] = []

    # ── Tier 1: PyMuPDF (fitz) ───────────────────────────────────────────
    text, tier1_warnings = _extract_with_pymupdf(raw_bytes, filename)
    warnings.extend(tier1_warnings)
    if text and len(text.strip()) >= _MIN_CHARS_PER_PAGE:
        logger.info("Tier 1 (PyMuPDF) succeeded for '%s': %d chars", filename, len(text))
        return text, warnings

    logger.info("Tier 1 (PyMuPDF) yielded %d chars for '%s', trying pypdf...",
                len(text.strip()) if text else 0, filename)

    # ── Tier 2: pypdf ────────────────────────────────────────────────────
    text, tier2_warnings = _extract_with_pypdf(raw_bytes, filename)
    warnings.extend(tier2_warnings)
    if text and len(text.strip()) >= _MIN_CHARS_PER_PAGE:
        logger.info("Tier 2 (pypdf) succeeded for '%s': %d chars", filename, len(text))
        return text, warnings

    logger.info("Tier 2 (pypdf) yielded %d chars for '%s', trying pdfplumber...",
                len(text.strip()) if text else 0, filename)

    # ── Tier 3: pdfplumber (full) ────────────────────────────────────────
    text, tier3_warnings = _extract_with_pdfplumber(raw_bytes, filename)
    warnings.extend(tier3_warnings)
    if text and len(text.strip()) >= _MIN_CHARS_PER_PAGE:
        logger.info("Tier 3 (pdfplumber) succeeded for '%s': %d chars", filename, len(text))
        return text, warnings

    logger.warning("All 3 tiers failed for '%s'. Returning whatever we have.", filename)
    # Return the best we got (even if short)
    return text.strip() if text else "", warnings


# ── Tier 1: PyMuPDF ──────────────────────────────────────────────────────────

def _extract_with_pymupdf(raw_bytes: bytes, filename: str) -> tuple[str, list[str]]:
    """Extract text using PyMuPDF (fitz)."""
    warnings: list[str] = []
    pages_text: list[str] = []

    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.warning("PyMuPDF not installed, skipping tier 1")
        warnings.append("PyMuPDF not available – install 'pymupdf' for best results.")
        return "", warnings

    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        logger.info("PyMuPDF opened '%s': %d pages", filename, len(doc))

        for page_num in range(len(doc)):
            page = doc[page_num]
            try:
                # Try text extraction with multiple options
                text = page.get_text("text")
                if not text or not isinstance(text, str) or len(text.strip()) < _MIN_CHARS_PER_PAGE:
                    # Try "blocks" mode which sometimes catches more
                    blocks = page.get_text("blocks")
                    if isinstance(blocks, list):
                        text = "\n".join(
                            str(block[4]) for block in blocks
                            if isinstance(block, (list, tuple))
                            and len(block) > 6
                            and block[6] == 0  # text blocks only (not images)
                        )
                    else:
                        text = ""
                if text and isinstance(text, str) and text.strip():
                    pages_text.append(text.strip())
                else:
                    warnings.append(
                        f"Page {page_num + 1}: no text found (may be image/scan)."
                    )
            except Exception as exc:
                logger.warning("PyMuPDF page %d error: %s", page_num + 1, exc)
                warnings.append(f"Page {page_num + 1}: extraction error ({exc})")

        doc.close()
    except Exception as exc:
        logger.warning("PyMuPDF failed to open '%s': %s", filename, exc)
        warnings.append(f"PyMuPDF could not open file: {exc}")

    return "\n\n".join(pages_text), warnings


# ── Tier 2: pypdf ────────────────────────────────────────────────────────────

def _extract_with_pypdf(raw_bytes: bytes, filename: str) -> tuple[str, list[str]]:
    """Extract text using pypdf."""
    warnings: list[str] = []
    pages_text: list[str] = []

    try:
        from pypdf import PdfReader
    except ImportError:
        warnings.append("pypdf not installed.")
        return "", warnings

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        logger.info("pypdf opened '%s': %d pages", filename, len(reader.pages))

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
                if text:
                    pages_text.append(text)
                else:
                    warnings.append(f"Page {page_num}: pypdf found no text.")
            except Exception as exc:
                logger.warning("pypdf page %d error: %s", page_num, exc)
    except Exception as exc:
        logger.warning("pypdf failed for '%s': %s", filename, exc)
        warnings.append(f"pypdf error: {exc}")

    return "\n\n".join(pages_text), warnings


# ── Tier 3: pdfplumber ───────────────────────────────────────────────────────

def _extract_with_pdfplumber(raw_bytes: bytes, filename: str) -> tuple[str, list[str]]:
    """Extract text using pdfplumber."""
    warnings: list[str] = []
    pages_text: list[str] = []

    try:
        import pdfplumber
    except ImportError:
        warnings.append("pdfplumber not installed.")
        return "", warnings

    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            logger.info("pdfplumber opened '%s': %d pages", filename, len(pdf.pages))

            for page_num, page in enumerate(pdf.pages, start=1):
                try:
                    text = (page.extract_text() or "").strip()
                    if not text:
                        # Try extracting tables as fallback
                        tables = page.extract_tables()
                        if tables:
                            table_texts = []
                            for table in tables:
                                for row in table:
                                    if row:
                                        table_texts.append(
                                            " | ".join(
                                                cell or "" for cell in row
                                            )
                                        )
                            text = "\n".join(table_texts).strip()

                    if text:
                        pages_text.append(text)
                    else:
                        warnings.append(
                            f"Page {page_num}: no text found by pdfplumber."
                        )
                except Exception as exc:
                    logger.warning("pdfplumber page %d error: %s", page_num, exc)
    except Exception as exc:
        logger.warning("pdfplumber failed for '%s': %s", filename, exc)
        warnings.append(f"pdfplumber error: {exc}")

    return "\n\n".join(pages_text), warnings


# ══════════════════════════════════════════════════════════════════════════════
# Page-level extraction (for Q&A with page number references)
# ══════════════════════════════════════════════════════════════════════════════


async def extract_text_with_pages(file: UploadFile) -> tuple[list[dict], list[str]]:
    """
    Extract text from an uploaded file, preserving page boundaries.

    Parameters
    ----------
    file : UploadFile
        The uploaded file (PDF or plain text).

    Returns
    -------
    tuple[list[dict], list[str]]
        (pages, warnings) where each page is ``{"page_number": int, "text": str}``.
    """
    filename = file.filename or "unknown"
    content = await file.read()
    await file.seek(0)

    logger.info("Page-level parser received file '%s' (%d bytes)", filename, len(content))

    if filename.lower().endswith(".pdf"):
        return _extract_pdf_pages(content, filename)

    # Plain text → single page
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("latin-1")

    return [{"page_number": 1, "text": text.strip()}], []


def _extract_pdf_pages(
    raw_bytes: bytes, filename: str,
) -> tuple[list[dict], list[str]]:
    """Three-tier page-level PDF extraction."""
    warnings: list[str] = []

    # Tier 1: PyMuPDF
    pages, t1w = _pages_with_pymupdf(raw_bytes, filename)
    warnings.extend(t1w)
    if pages:
        logger.info("Tier 1 pages (PyMuPDF) succeeded for '%s': %d pages", filename, len(pages))
        return pages, warnings

    # Tier 2: pypdf
    pages, t2w = _pages_with_pypdf(raw_bytes, filename)
    warnings.extend(t2w)
    if pages:
        logger.info("Tier 2 pages (pypdf) succeeded for '%s': %d pages", filename, len(pages))
        return pages, warnings

    # Tier 3: pdfplumber
    pages, t3w = _pages_with_pdfplumber(raw_bytes, filename)
    warnings.extend(t3w)
    if pages:
        logger.info("Tier 3 pages (pdfplumber) succeeded for '%s': %d pages", filename, len(pages))
        return pages, warnings

    logger.warning("All tiers failed for page-level extraction of '%s'.", filename)
    return [], warnings


def _pages_with_pymupdf(
    raw_bytes: bytes, filename: str,
) -> tuple[list[dict], list[str]]:
    """Extract per-page text using PyMuPDF."""
    warnings: list[str] = []
    pages: list[dict] = []

    try:
        import fitz
    except ImportError:
        return [], ["PyMuPDF not available."]

    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        for page_num in range(len(doc)):
            page = doc[page_num]
            try:
                text = page.get_text("text")
                if not text or not isinstance(text, str) or len(text.strip()) < _MIN_CHARS_PER_PAGE:
                    blocks = page.get_text("blocks")
                    if isinstance(blocks, list):
                        text = "\n".join(
                            str(block[4]) for block in blocks
                            if isinstance(block, (list, tuple))
                            and len(block) > 6
                            and block[6] == 0
                        )
                    else:
                        text = ""
                if text and isinstance(text, str) and text.strip():
                    pages.append({"page_number": page_num + 1, "text": text.strip()})
                else:
                    warnings.append(f"Page {page_num + 1}: no text found.")
            except Exception as exc:
                warnings.append(f"Page {page_num + 1}: error ({exc})")
        doc.close()
    except Exception as exc:
        warnings.append(f"PyMuPDF open error: {exc}")

    return pages, warnings


def _pages_with_pypdf(
    raw_bytes: bytes, filename: str,
) -> tuple[list[dict], list[str]]:
    """Extract per-page text using pypdf."""
    warnings: list[str] = []
    pages: list[dict] = []

    try:
        from pypdf import PdfReader
    except ImportError:
        return [], ["pypdf not installed."]

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append({"page_number": page_num, "text": text})
                else:
                    warnings.append(f"Page {page_num}: pypdf found no text.")
            except Exception as exc:
                warnings.append(f"Page {page_num}: pypdf error ({exc})")
    except Exception as exc:
        warnings.append(f"pypdf error: {exc}")

    return pages, warnings


def _pages_with_pdfplumber(
    raw_bytes: bytes, filename: str,
) -> tuple[list[dict], list[str]]:
    """Extract per-page text using pdfplumber."""
    warnings: list[str] = []
    pages: list[dict] = []

    try:
        import pdfplumber
    except ImportError:
        return [], ["pdfplumber not installed."]

    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                try:
                    text = (page.extract_text() or "").strip()
                    if not text:
                        tables = page.extract_tables()
                        if tables:
                            table_texts = []
                            for table in tables:
                                for row in table:
                                    if row:
                                        table_texts.append(
                                            " | ".join(cell or "" for cell in row)
                                        )
                            text = "\n".join(table_texts).strip()
                    if text:
                        pages.append({"page_number": page_num, "text": text})
                    else:
                        warnings.append(f"Page {page_num}: pdfplumber found no text.")
                except Exception as exc:
                    warnings.append(f"Page {page_num}: pdfplumber error ({exc})")
    except Exception as exc:
        warnings.append(f"pdfplumber error: {exc}")

    return pages, warnings
