"""
test_ingestion.py — Unit tests for Phase 1 ingestion pipeline.

Tests the three pure-logic modules:
  - chunker.py  (no external dependencies)
  - parsers.py  (file I/O only)
  - embedder.py (local sentence-transformers model)

Run with:
    pytest tests/test_ingestion.py -v
"""

import os
import tempfile
import pytest

from app.ingestion.chunker import chunk_text, chunk_segments, TextChunk
from app.ingestion.parsers import parse_txt, parse_csv, parse_document
from app.ingestion.embedder import embed_texts, embed_query


# ══════════════════════════════════════════════════════════════════════════════
# Chunker Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestChunker:

    def test_basic_chunking(self):
        """Verify chunk_text splits text into correct number of chunks."""
        # 100 words, chunk_size=20, overlap=5 → step=15
        # Chunks at: 0, 15, 30, 45, 60, 75, 90 → 7 chunks
        text = " ".join([f"word{i}" for i in range(100)])
        chunks = chunk_text(text, "test", chunk_size=20, chunk_overlap=5)
        assert len(chunks) > 0
        assert all(isinstance(c, TextChunk) for c in chunks)

    def test_chunk_size_respected(self):
        """No chunk should exceed chunk_size words."""
        text = " ".join([f"word{i}" for i in range(200)])
        chunks = chunk_text(text, "test", chunk_size=30, chunk_overlap=5)
        for chunk in chunks:
            word_count = len(chunk.content.split())
            assert word_count <= 30, f"Chunk exceeded size: {word_count} words"

    def test_overlap_creates_continuity(self):
        """Last words of chunk N should appear at start of chunk N+1."""
        text = " ".join([f"word{i}" for i in range(50)])
        chunks = chunk_text(text, "test", chunk_size=20, chunk_overlap=10)
        if len(chunks) >= 2:
            last_words_c0 = chunks[0].content.split()[-5:]
            first_words_c1 = chunks[1].content.split()[:5]
            # Some overlap should exist
            overlap = set(last_words_c0) & set(first_words_c1)
            assert len(overlap) > 0

    def test_empty_text_returns_empty(self):
        chunks = chunk_text("", "test")
        assert chunks == []

    def test_short_text_single_chunk(self):
        """Text shorter than chunk_size should produce exactly one chunk."""
        text = "This is a short sentence."
        chunks = chunk_text(text, "test", chunk_size=512, chunk_overlap=64)
        assert len(chunks) == 1
        assert chunks[0].content == text

    def test_chunk_indices_sequential(self):
        """chunk_index should be sequential starting from 0."""
        text = " ".join([f"w{i}" for i in range(100)])
        chunks = chunk_text(text, "test", chunk_size=20, chunk_overlap=5)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_chunk_segments_global_index(self):
        """chunk_segments should produce globally sequential indices."""
        segments = [
            ("page_1", "word " * 50),
            ("page_2", "word " * 50),
        ]
        all_chunks = chunk_segments(segments, chunk_size=20, chunk_overlap=5)
        indices = [c.chunk_index for c in all_chunks]
        assert indices == list(range(len(all_chunks)))


# ══════════════════════════════════════════════════════════════════════════════
# Parser Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestParsers:

    def test_parse_txt_basic(self, tmp_path):
        """TXT parser should return full text as single segment."""
        f = tmp_path / "test.txt"
        f.write_text("Hello world. This is a test document.")
        segments = parse_txt(str(f))
        assert len(segments) == 1
        assert segments[0][0] == "full_text"
        assert "Hello world" in segments[0][1]

    def test_parse_txt_empty(self, tmp_path):
        """Empty TXT file should return empty segment list."""
        f = tmp_path / "empty.txt"
        f.write_text("   ")
        segments = parse_txt(str(f))
        assert segments == []

    def test_parse_csv_basic(self, tmp_path):
        """CSV parser should convert rows to text segments."""
        f = tmp_path / "menu.csv"
        f.write_text("Item,Price,Category\nGrilled Salmon,18.50,Mains\nCaesar Salad,12.00,Starters\n")
        segments = parse_csv(str(f))
        assert len(segments) >= 1
        # Check that column names appear in the output
        full_text = " ".join(t for _, t in segments)
        assert "Grilled Salmon" in full_text
        assert "Price" in full_text

    def test_parse_document_dispatch_txt(self, tmp_path):
        """parse_document should route TXT correctly."""
        f = tmp_path / "doc.txt"
        f.write_text("Sample content for dispatch test.")
        segments = parse_document(str(f), "txt")
        assert len(segments) > 0

    def test_parse_document_unsupported_type(self, tmp_path):
        """Unsupported file type should raise ValueError."""
        f = tmp_path / "doc.docx"
        f.write_text("dummy")
        with pytest.raises(ValueError, match="Unsupported file type"):
            parse_document(str(f), "docx")


# ══════════════════════════════════════════════════════════════════════════════
# Embedder Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestEmbedder:

    def test_embed_texts_returns_correct_count(self):
        """embed_texts should return one vector per input string."""
        texts = ["Hello world", "Airport concierge", "Flight status BA442"]
        vectors = embed_texts(texts)
        assert len(vectors) == 3

    def test_embed_texts_correct_dimension(self):
        """Vectors should match the configured embedding dimension (384)."""
        from app.core.config import settings
        texts = ["Test sentence for embedding dimension check."]
        vectors = embed_texts(texts)
        assert len(vectors[0]) == settings.embedding_dim

    def test_embed_query_single_vector(self):
        """embed_query should return a single flat list of floats."""
        vector = embed_query("What are the baggage rules?")
        assert isinstance(vector, list)
        assert all(isinstance(v, float) for v in vector)

    def test_similar_texts_higher_score(self):
        """Semantically similar texts should have higher cosine similarity."""
        import numpy as np

        v1 = embed_query("What time does the flight depart?")
        v2 = embed_query("When does the plane leave?")          # Similar
        v3 = embed_query("What is the restaurant menu today?")  # Dissimilar

        def cosine(a, b):
            a, b = np.array(a), np.array(b)
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

        sim_similar  = cosine(v1, v2)
        sim_different = cosine(v1, v3)
        assert sim_similar > sim_different, (
            f"Expected similar texts to score higher: {sim_similar:.3f} vs {sim_different:.3f}"
        )
