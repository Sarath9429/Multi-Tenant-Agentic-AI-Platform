"""
models.py — SQLAlchemy ORM table definitions.

Tables:
  - tenants       : Companies using the platform
  - agents        : AI agents belonging to a tenant
  - documents     : Uploaded files (PDF, CSV, etc.)
  - document_chunks: Chunked text from documents (with vector IDs)

Multi-tenancy is enforced by:
  1. tenant_id FK on every resource table
  2. Row-Level Security policies (applied via Alembic migration — see notes)
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Column, String, Text, Integer, Boolean,
    DateTime, ForeignKey, JSON, Enum
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
import enum

from app.core.database import Base


def gen_uuid():
    return str(uuid.uuid4())

def utcnow():
    """Timezone-aware UTC timestamp for SQLAlchemy defaults."""
    return datetime.now(timezone.utc)


# ─── Enums ────────────────────────────────────────────────────────────────────

class DocumentStatus(str, enum.Enum):
    PENDING   = "pending"    # Uploaded, not yet processed
    INDEXING  = "indexing"   # Chunking + embedding in progress
    INDEXED   = "indexed"    # Fully indexed in Pinecone
    FAILED    = "failed"     # Processing error


class AgentStatus(str, enum.Enum):
    DRAFT  = "draft"
    ACTIVE = "active"
    PAUSED = "paused"


# ─── Tenant ───────────────────────────────────────────────────────────────────

class Tenant(Base):
    """
    Represents a company/organization on the platform.
    Every other resource is scoped to a tenant.
    """
    __tablename__ = "tenants"

    id         = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    name       = Column(String(255), nullable=False, unique=True)
    slug       = Column(String(100), nullable=False, unique=True)  # URL-safe identifier
    is_active  = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    # Relationships
    agents    = relationship("Agent",    back_populates="tenant", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="tenant", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Tenant id={self.id} slug={self.slug}>"


# ─── Agent ────────────────────────────────────────────────────────────────────

class Agent(Base):
    """
    An AI agent configuration owned by a tenant.
    Defines persona, tools, knowledge base, and optional LoRA adapter.
    """
    __tablename__ = "agents"

    id            = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    tenant_id     = Column(UUID(as_uuid=False), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)
    name          = Column(String(255), nullable=False)
    description   = Column(Text, nullable=True)

    # Core configuration
    system_prompt = Column(Text, nullable=False)                   # Agent persona / task framing
    tools_config  = Column(JSON, default=list)                     # List of tool manifests
    lora_adapter  = Column(String(255), nullable=True)             # LoRA adapter ID (optional)

    status        = Column(Enum(AgentStatus), default=AgentStatus.DRAFT, nullable=False)
    created_at    = Column(DateTime, default=utcnow, nullable=False)
    updated_at    = Column(DateTime, default=utcnow, onupdate=utcnow)

    # Relationships
    tenant    = relationship("Tenant",   back_populates="agents")
    documents = relationship("Document", back_populates="agent")

    def __repr__(self):
        return f"<Agent id={self.id} name={self.name} tenant={self.tenant_id}>"


# ─── Document ────────────────────────────────────────────────────────────────

class Document(Base):
    """
    A file uploaded by a tenant for RAG indexing.
    Tracks processing state and links to its chunks.
    """
    __tablename__ = "documents"

    id          = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    tenant_id   = Column(UUID(as_uuid=False), ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False, index=True)
    agent_id    = Column(UUID(as_uuid=False), ForeignKey("agents.id",  ondelete="CASCADE"), nullable=False, index=True)
    filename    = Column(String(512), nullable=False)
    file_type   = Column(String(50),  nullable=False)   # "pdf" | "csv" | "txt"
    file_path   = Column(String(1024), nullable=False)  # Path on disk
    file_size   = Column(Integer, nullable=False)       # Bytes
    status      = Column(Enum(DocumentStatus), default=DocumentStatus.PENDING, nullable=False)
    error_msg   = Column(Text, nullable=True)           # Set if status = FAILED
    chunk_count = Column(Integer, default=0)            # Number of chunks indexed
    created_at  = Column(DateTime, default=utcnow, nullable=False)
    updated_at  = Column(DateTime, default=utcnow, onupdate=utcnow)

    # Relationships
    tenant = relationship("Tenant", back_populates="documents")
    agent  = relationship("Agent",  back_populates="documents")
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Document id={self.id} file={self.filename} status={self.status}>"


# ─── DocumentChunk ───────────────────────────────────────────────────────────

class DocumentChunk(Base):
    """
    A single text chunk from a document.
    vector_id is the ID of the corresponding vector in Pinecone.
    """
    __tablename__ = "document_chunks"

    id          = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    document_id = Column(UUID(as_uuid=False), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id   = Column(UUID(as_uuid=False), nullable=False, index=True)  # Denormalized for fast RLS
    agent_id    = Column(UUID(as_uuid=False), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)   # Position within the document
    content     = Column(Text, nullable=False)       # Raw text of this chunk
    vector_id   = Column(String(255), nullable=True) # Pinecone vector ID
    token_count = Column(Integer, nullable=True)
    created_at  = Column(DateTime, default=utcnow, nullable=False)

    # Relationship
    document = relationship("Document", back_populates="chunks")

    def __repr__(self):
        return f"<Chunk id={self.id} doc={self.document_id} idx={self.chunk_index}>"
