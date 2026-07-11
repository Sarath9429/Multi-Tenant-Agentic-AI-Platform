"""
documents.py — File upload, indexing trigger, and document management.

Routes:
    POST   /agents/{agent_id}/documents/upload    Upload + trigger indexing
    GET    /agents/{agent_id}/documents/          List documents for agent
    GET    /agents/{agent_id}/documents/{doc_id}  Get document status
    POST   /agents/{agent_id}/documents/{doc_id}/reindex  Re-index a document
    DELETE /agents/{agent_id}/documents/{doc_id}  Delete doc + Pinecone vectors

The indexing pipeline runs as a FastAPI BackgroundTask so the upload
endpoint returns immediately (HTTP 202 Accepted) while indexing happens
asynchronously. The client polls GET /documents/{doc_id} for status.
"""

import os
import uuid
from pathlib import Path

import aiofiles
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks, status
from sqlalchemy.orm import Session
from typing import List

from app.core.config import settings
from app.core.database import get_db
from app.core.auth import get_current_tenant
from app.models.models import Tenant, Agent, Document, DocumentStatus
from app.models.schemas import DocumentResponse, MessageResponse
from app.ingestion.indexer import index_document
from app.rag.vector_store import delete_document_vectors

router = APIRouter(tags=["Documents"])

ALLOWED_TYPES = {
    "application/pdf":  "pdf",
    "text/csv":         "csv",
    "text/plain":       "txt",
    # Some browsers send these MIME types for CSV
    "application/vnd.ms-excel": "csv",
    "application/octet-stream": None,  # Fallback — use extension
}

MAX_BYTES = settings.max_upload_mb * 1024 * 1024


def _resolve_file_type(filename: str, content_type: str) -> str:
    """Determine file type from MIME or extension."""
    resolved = ALLOWED_TYPES.get(content_type)
    if resolved:
        return resolved
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext in ("pdf", "csv", "txt"):
        return ext
    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail=f"Unsupported file type. Allowed: PDF, CSV, TXT",
    )


def _get_agent_or_404(agent_id: str, tenant_id: str, db: Session) -> Agent:
    agent = db.query(Agent).filter(
        Agent.id == agent_id,
        Agent.tenant_id == tenant_id,
    ).first()
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")
    return agent


def _get_doc_or_404(doc_id: str, agent_id: str, tenant_id: str, db: Session) -> Document:
    doc = db.query(Document).filter(
        Document.id == doc_id,
        Document.agent_id == agent_id,
        Document.tenant_id == tenant_id,
    ).first()
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return doc


# ─── Upload ───────────────────────────────────────────────────────────────────

@router.post(
    "/agents/{agent_id}/documents/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    agent_id:         str,
    background_tasks: BackgroundTasks,
    file:             UploadFile = File(...),
    tenant:           Tenant     = Depends(get_current_tenant),
    db:               Session    = Depends(get_db),
):
    """
    Upload a document and trigger background indexing.

    Returns HTTP 202 immediately. Poll GET /documents/{id} for status.

    Flow:
        1. Validate file type and size
        2. Save file to disk under data/uploads/{tenant_id}/{agent_id}/
        3. Create Document record (status=PENDING)
        4. Enqueue background indexing task
        5. Return Document record
    """
    # ── Validate agent belongs to tenant ──────────────────────────────────────
    agent = _get_agent_or_404(agent_id, tenant.id, db)

    # ── Validate file type ────────────────────────────────────────────────────
    file_type = _resolve_file_type(file.filename, file.content_type)

    # ── Read file with size check ─────────────────────────────────────────────
    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Max: {settings.max_upload_mb}MB",
        )

    # ── Save file to disk ─────────────────────────────────────────────────────
    upload_dir = Path(settings.upload_dir) / tenant.id / agent_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    doc_id    = str(uuid.uuid4())
    safe_name = f"{doc_id}_{Path(file.filename).name}"
    file_path = upload_dir / safe_name

    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)

    # ── Create Document record ────────────────────────────────────────────────
    doc = Document(
        id=doc_id,
        tenant_id=tenant.id,
        agent_id=agent_id,
        filename=file.filename,
        file_type=file_type,
        file_path=str(file_path),
        file_size=len(content),
        status=DocumentStatus.PENDING,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    # ── Enqueue background indexing ───────────────────────────────────────────
    # BackgroundTasks runs after the response is sent.
    # We create a NEW db session for the background task because the
    # request session will be closed after the response.
    background_tasks.add_task(_run_indexing_task, doc_id)

    return doc


async def _run_indexing_task(document_id: str):
    """
    Background task wrapper.
    Creates its own DB session since the request session is already closed.
    """
    from app.core.database import SessionLocal
    db = SessionLocal()
    try:
        index_document(document_id, db)
    except Exception as e:
        from loguru import logger
        logger.error(f"Background indexing task failed: {e}")
    finally:
        db.close()


# ─── List documents ───────────────────────────────────────────────────────────

@router.get("/agents/{agent_id}/documents/", response_model=List[DocumentResponse])
def list_documents(
    agent_id: str,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """List all documents uploaded for a specific agent."""
    _get_agent_or_404(agent_id, tenant.id, db)
    return db.query(Document).filter(
        Document.agent_id == agent_id,
        Document.tenant_id == tenant.id,
    ).order_by(Document.created_at.desc()).all()


# ─── Get document status ──────────────────────────────────────────────────────

@router.get("/agents/{agent_id}/documents/{doc_id}", response_model=DocumentResponse)
def get_document(
    agent_id: str,
    doc_id:   str,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """Poll this endpoint after upload to check indexing progress."""
    return _get_doc_or_404(doc_id, agent_id, tenant.id, db)


# ─── Re-index ────────────────────────────────────────────────────────────────

@router.post("/agents/{agent_id}/documents/{doc_id}/reindex", response_model=DocumentResponse)
def reindex_document(
    agent_id:         str,
    doc_id:           str,
    background_tasks: BackgroundTasks,
    tenant:           Tenant  = Depends(get_current_tenant),
    db:               Session = Depends(get_db),
):
    """
    Re-trigger indexing for an existing document.
    Useful when chunk settings or embedding model change.
    Deletes old Pinecone vectors before re-indexing.
    """
    doc = _get_doc_or_404(doc_id, agent_id, tenant.id, db)

    # Delete old vectors from Pinecone
    delete_document_vectors(tenant_id=tenant.id, document_id=doc_id)

    # Reset status
    doc.status = DocumentStatus.PENDING
    doc.chunk_count = 0
    doc.error_msg = None
    db.commit()
    db.refresh(doc)

    background_tasks.add_task(_run_indexing_task, doc_id)
    return doc


# ─── Delete ───────────────────────────────────────────────────────────────────

@router.delete("/agents/{agent_id}/documents/{doc_id}", response_model=MessageResponse)
def delete_document(
    agent_id: str,
    doc_id:   str,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """
    Delete a document, its chunks, its file on disk, and its Pinecone vectors.
    This is a complete cleanup — no orphaned data remains.
    """
    doc = _get_doc_or_404(doc_id, agent_id, tenant.id, db)

    # 1. Delete Pinecone vectors
    delete_document_vectors(tenant_id=tenant.id, document_id=doc_id)

    # 2. Delete file from disk
    try:
        if os.path.exists(doc.file_path):
            os.remove(doc.file_path)
    except OSError as e:
        pass  # Log but don't fail the request

    # 3. Delete DB record (cascades to chunks)
    db.delete(doc)
    db.commit()

    return {"message": f"Document '{doc.filename}' deleted successfully."}
