"""
parsers.py — Extract raw text from uploaded files.

Supported formats:
  - PDF  → pypdf
  - CSV  → pandas
  - TXT  → plain read

Each parser returns a list of (page_or_row_label, text) tuples,
which the chunker then splits into fixed-size chunks.
"""

import io
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from pypdf import PdfReader
from loguru import logger


# ─── Type alias ───────────────────────────────────────────────────────────────
# (source_label, text_content)
TextSegment = Tuple[str, str]


# ─── PDF Parser ───────────────────────────────────────────────────────────────

def parse_pdf(file_path: str) -> List[TextSegment]:
    """
    Extract text from each page of a PDF.
    Returns one segment per page with label "page_{n}".

    Why page-level segmentation?
    Keeping page boundaries allows us to store page metadata in Pinecone,
    which helps users cite the exact page when a chunk is retrieved.
    """
    segments = []
    reader = PdfReader(file_path)

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            segments.append((f"page_{i + 1}", text.strip()))

    logger.info(f"PDF parsed: {len(segments)} pages extracted from {Path(file_path).name}")
    return segments


# ─── CSV Parser ───────────────────────────────────────────────────────────────

def parse_csv(file_path: str, rows_per_segment: int = 20) -> List[TextSegment]:
    """
    Convert CSV rows to natural-language-style text segments.
    Groups `rows_per_segment` rows per segment.

    Why convert to text?
    LLMs understand natural language better than raw CSV strings.
    Converting "column: value" pairs to sentences improves retrieval quality.

    Example output for a menu CSV:
        "Item: Grilled Salmon. Price: £18.50. Category: Mains. Calories: 420."
    """
    df = pd.read_csv(file_path)
    df = df.fillna("")  # Replace NaN with empty string

    segments = []
    rows = df.to_dict(orient="records")

    for i in range(0, len(rows), rows_per_segment):
        batch = rows[i: i + rows_per_segment]
        lines = []
        for row in batch:
            # Format each row as "Key: Value. Key: Value. ..."
            pairs = [f"{k}: {v}" for k, v in row.items() if str(v).strip()]
            lines.append(". ".join(pairs) + ".")
        text = "\n".join(lines)
        segments.append((f"rows_{i + 1}_to_{i + len(batch)}", text))

    logger.info(f"CSV parsed: {len(segments)} segments from {len(rows)} rows in {Path(file_path).name}")
    return segments


# ─── Plain Text Parser ────────────────────────────────────────────────────────

def parse_txt(file_path: str) -> List[TextSegment]:
    """
    Read plain text file as a single segment.
    The chunker will split it into fixed-size chunks downstream.
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read().strip()

    if not text:
        logger.warning(f"TXT file is empty: {file_path}")
        return []

    logger.info(f"TXT parsed: {len(text)} characters from {Path(file_path).name}")
    return [("full_text", text)]


# ─── Dispatcher ───────────────────────────────────────────────────────────────

def parse_document(file_path: str, file_type: str) -> List[TextSegment]:
    """
    Route to the correct parser based on file_type.
    Raises ValueError for unsupported types.
    """
    parsers = {
        "pdf": parse_pdf,
        "csv": parse_csv,
        "txt": parse_txt,
    }

    parser = parsers.get(file_type.lower())
    if not parser:
        raise ValueError(
            f"Unsupported file type: '{file_type}'. "
            f"Supported: {list(parsers.keys())}"
        )

    return parser(file_path)
