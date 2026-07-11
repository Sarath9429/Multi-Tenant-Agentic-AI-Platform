"""
chunker.py — Split text segments into fixed-size overlapping chunks.

Why overlapping chunks?
If a sentence spans a chunk boundary, neither chunk contains the full context.
Overlap ensures the boundary content appears in at least one complete chunk,
improving retrieval recall for queries that match that boundary content.

Strategy: word-level sliding window.
  - chunk_size   = max words per chunk (default 512)
  - chunk_overlap = words carried over from previous chunk (default 64)
"""

from dataclasses import dataclass
from typing import List

from app.core.config import settings


@dataclass
class TextChunk:
    """A single chunk ready for embedding and indexing."""
    chunk_index: int        # 0-based position within the document
    source_label: str       # e.g. "page_3" or "rows_1_to_20"
    content: str            # Raw text content
    token_count: int        # Approximate word count (used as proxy for tokens)


def chunk_text(
    text: str,
    source_label: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
    start_index: int = 0,
) -> List[TextChunk]:
    """
    Split a single text string into overlapping word-based chunks.

    Args:
        text:          Input text to chunk.
        source_label:  Metadata label for this text (e.g. "page_1").
        chunk_size:    Max words per chunk. Defaults to settings.chunk_size.
        chunk_overlap: Overlap words between chunks. Defaults to settings.chunk_overlap.
        start_index:   Starting chunk_index (used when concatenating chunks
                       from multiple segments of the same document).

    Returns:
        List of TextChunk objects.
    """
    chunk_size    = chunk_size    or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    words = text.split()
    if not words:
        return []

    chunks = []
    pos = 0          # Current word position
    chunk_idx = start_index

    while pos < len(words):
        end = min(pos + chunk_size, len(words))
        chunk_words = words[pos:end]
        content = " ".join(chunk_words)

        chunks.append(TextChunk(
            chunk_index=chunk_idx,
            source_label=source_label,
            content=content,
            token_count=len(chunk_words),
        ))

        chunk_idx += 1

        # Advance by (chunk_size - overlap) to create the sliding window.
        # If overlap >= chunk_size, we'd loop forever — guard against that.
        step = max(1, chunk_size - chunk_overlap)
        pos += step

    return chunks


def chunk_segments(
    segments: List[tuple],   # List of (source_label, text) tuples from parsers
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[TextChunk]:
    """
    Chunk all segments from a parsed document into a flat list of TextChunks.
    Chunk indices are globally sequential across the document.

    Args:
        segments: Output from parsers.parse_document()

    Returns:
        Flat list of all chunks across all segments.
    """
    all_chunks: List[TextChunk] = []

    for source_label, text in segments:
        if not text.strip():
            continue

        new_chunks = chunk_text(
            text=text,
            source_label=source_label,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_index=len(all_chunks),  # Continue global index
        )
        all_chunks.extend(new_chunks)

    return all_chunks
