"""
indexer.py — Orchestrates the full RAG indexing pipeline.

Pipeline stages:
  1. Parse   → extract text from file (PDF / CSV / TXT)
  2. Chunk   → split into overlapping word-level windows
  3. Embed   → generate dense vectors via sentence-transformers
  4. Upsert  → store vectors in Pinecone (tenant-namespaced)
  5. Persist → save chunk records to PostgreSQL
  6. Update  → mark document status as INDEXED or FAILED

This function is called by the background task after file upload.
"""

from sqlalchemy.orm import Session
from loguru import logger

from app.models.models import Document, DocumentChunk, DocumentStatus
from app.ingestion.parsers import parse_document
from app.ingestion.chunker import chunk_segments
from app.ingestion.embedder import embed_chunks
from app.rag.vector_store import upsert_vectors


def index_document(document_id: str, db: Session) -> None:
    """
    Run the full indexing pipeline for a document.

    Args:
        document_id: UUID of the Document record in PostgreSQL.
        db:          Active SQLAlchemy session.

    Side effects:
        - Upserts vectors into Pinecone
        - Creates DocumentChunk records in PostgreSQL
        - Updates Document.status to INDEXED or FAILED
        - Updates Document.chunk_count
    """
    # ── Step 0: Load document record ──────────────────────────────────────────
    doc: Document = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        logger.error(f"Document not found: {document_id}")
        return

    logger.info(f"Starting indexing | doc={document_id} file={doc.filename}")

    # Mark as in-progress
    doc.status = DocumentStatus.INDEXING
    db.commit()

    try:
        # ── Step 1: Parse ──────────────────────────────────────────────────────
        logger.debug(f"Parsing {doc.file_type.upper()} file: {doc.file_path}")
        segments = parse_document(doc.file_path, doc.file_type)

        if not segments:
            raise ValueError(f"No text extracted from {doc.filename}")

        # ── Step 2: Chunk ──────────────────────────────────────────────────────
        chunks = chunk_segments(segments)
        logger.info(f"Chunked into {len(chunks)} chunks")

        if not chunks:
            raise ValueError("Chunking produced 0 chunks")

        # ── Step 3: Embed ──────────────────────────────────────────────────────
        logger.debug("Generating embeddings...")
        embedding_records = embed_chunks(chunks)
        logger.info(f"Generated {len(embedding_records)} embedding vectors")

        # ── Step 4: Upsert to Pinecone ────────────────────────────────────────
        total_upserted = upsert_vectors(
            tenant_id=doc.tenant_id,
            agent_id=doc.agent_id,
            document_id=document_id,
            records=embedding_records,
        )

        # ── Step 5: Persist chunks to PostgreSQL ──────────────────────────────
        # First, delete any existing chunks (handles re-indexing case)
        db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete()

        chunk_records = []
        for chunk, emb_rec in zip(chunks, embedding_records):
            chunk_records.append(DocumentChunk(
                document_id=document_id,
                tenant_id=doc.tenant_id,
                agent_id=doc.agent_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                vector_id=f"{document_id}_{emb_rec['id']}",  # Must match Pinecone ID
                token_count=chunk.token_count,
            ))

        db.bulk_save_objects(chunk_records)

        # ── Step 6: Mark document as INDEXED ──────────────────────────────────
        doc.status = DocumentStatus.INDEXED
        doc.chunk_count = len(chunk_records)
        db.commit()

        logger.info(
            f"Indexing complete | doc={document_id} "
            f"chunks={len(chunk_records)} vectors={total_upserted}"
        )

    except Exception as e:
        logger.error(f"Indexing failed for doc={document_id}: {e}")
        doc.status = DocumentStatus.FAILED
        doc.error_msg = str(e)
        db.commit()
        raise
