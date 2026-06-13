"""
Sliding-window text chunker with session metadata tagging.

Splits text into fixed-size token windows (whitespace tokens) with
configurable overlap, and attaches session isolation metadata to each chunk.
"""

from __future__ import annotations

def chunk_text(
    text: str,
    session_id: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[dict]:
    """
    Split *text* into overlapping chunks of approximately *chunk_size* tokens.

    Parameters
    ----------
    text : str
        The full extracted text to chunk.
    session_id : str
        Session identifier attached as metadata for user/session isolation.
    chunk_size : int
        Maximum number of whitespace-delimited tokens per chunk.
    chunk_overlap : int
        Number of overlapping tokens between consecutive chunks.

    Returns
    -------
    list[dict]
        Each dict has keys: ``id``, ``text``, ``metadata``.
    """
    if not text or not text.strip():
        return []

    tokens = text.split()
    chunks: list[dict] = []
    step = max(chunk_size - chunk_overlap, 1)

    for i, start in enumerate(range(0, len(tokens), step)):
        window = tokens[start : start + chunk_size]
        if not window:
            break

        chunk_text_str = " ".join(window)
        chunk_id = f"{session_id}_chunk_{i}"

        chunks.append(
            {
                "id": chunk_id,
                "text": chunk_text_str,
                "metadata": {
                    "session_id": session_id,
                    "chunk_index": i,
                    "token_count": len(window),
                    "chunk_id": chunk_id,
                },
            }
        )

        # Stop if we've consumed all tokens
        if start + chunk_size >= len(tokens):
            break

    return chunks


def chunk_pages(
    pages: list[dict],
    session_id: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[dict]:
    """
    Split page-segmented text into overlapping chunks, tracking page numbers.

    Parameters
    ----------
    pages : list[dict]
        Each dict has ``page_number`` (int) and ``text`` (str).
    session_id : str
        Session identifier for metadata.
    chunk_size : int
        Maximum tokens per chunk.
    chunk_overlap : int
        Overlapping tokens between consecutive chunks.

    Returns
    -------
    list[dict]
        Each dict has keys: ``id``, ``text``, ``metadata`` where metadata
        includes ``page_numbers`` — the list of pages the chunk spans.
    """
    if not pages:
        return []

    # Build a flat token list with page provenance for each token
    token_pages: list[tuple[str, int]] = []  # (token, page_number)
    for page in pages:
        page_num = page["page_number"]
        page_text = page.get("text", "")
        if not page_text or not page_text.strip():
            continue
        for tok in page_text.split():
            token_pages.append((tok, page_num))

    if not token_pages:
        return []

    chunks: list[dict] = []
    step = max(chunk_size - chunk_overlap, 1)

    for i, start in enumerate(range(0, len(token_pages), step)):
        window = token_pages[start : start + chunk_size]
        if not window:
            break

        chunk_text_str = " ".join(tok for tok, _ in window)
        chunk_id = f"{session_id}_chunk_{i}"
        page_nums = sorted(set(pg for _, pg in window))

        chunks.append(
            {
                "id": chunk_id,
                "text": chunk_text_str,
                "metadata": {
                    "session_id": session_id,
                    "chunk_index": i,
                    "token_count": len(window),
                    "chunk_id": chunk_id,
                    "page_numbers": ",".join(str(p) for p in page_nums),
                },
            }
        )

        if start + chunk_size >= len(token_pages):
            break

    return chunks
