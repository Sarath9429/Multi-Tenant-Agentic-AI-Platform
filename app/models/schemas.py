"""
schemas.py — Pydantic v2 request/response models.

Separated from ORM models (models.py) to follow the
Repository pattern: ORM = DB shape, Schema = API shape.
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Any
from datetime import datetime
import enum


# ─── Enums (mirrors ORM enums) ────────────────────────────────────────────────

class DocumentStatus(str, enum.Enum):
    PENDING  = "pending"
    INDEXING = "indexing"
    INDEXED  = "indexed"
    FAILED   = "failed"

class AgentStatus(str, enum.Enum):
    DRAFT  = "draft"
    ACTIVE = "active"
    PAUSED = "paused"


# ─── Tenant ───────────────────────────────────────────────────────────────────

class TenantCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=255, example="Heathrow Airport")
    slug: str = Field(..., min_length=2, max_length=100, pattern=r'^[a-z0-9\-]+$', example="heathrow-airport")

class TenantResponse(BaseModel):
    id:         str
    name:       str
    slug:       str
    is_active:  bool
    created_at: datetime

    model_config = {"from_attributes": True}


# ─── Agent ────────────────────────────────────────────────────────────────────

class AgentCreate(BaseModel):
    name:          str  = Field(..., min_length=2, max_length=255, example="Terminal 5 Concierge")
    description:   Optional[str] = None
    system_prompt: str  = Field(..., min_length=10, example="You are a helpful airport concierge for Terminal 5...")
    tools_config:  Optional[List[Any]] = Field(default_factory=list)
    lora_adapter:  Optional[str] = None

class AgentUpdate(BaseModel):
    name:          Optional[str] = None
    description:   Optional[str] = None
    system_prompt: Optional[str] = None
    tools_config:  Optional[List[Any]] = None
    lora_adapter:  Optional[str] = None
    status:        Optional[AgentStatus] = None

class AgentResponse(BaseModel):
    id:            str
    tenant_id:     str
    name:          str
    description:   Optional[str]
    system_prompt: str
    tools_config:  List[Any]
    lora_adapter:  Optional[str]
    status:        AgentStatus
    created_at:    datetime

    model_config = {"from_attributes": True}


# ─── Document ─────────────────────────────────────────────────────────────────

class DocumentResponse(BaseModel):
    id:          str
    tenant_id:   str
    agent_id:    str
    filename:    str
    file_type:   str
    file_size:   int
    status:      DocumentStatus
    chunk_count: int
    error_msg:   Optional[str]
    created_at:  datetime

    model_config = {"from_attributes": True}


# ─── RAG Query ────────────────────────────────────────────────────────────────

class RAGQueryRequest(BaseModel):
    query:   str   = Field(..., min_length=1, max_length=2000, example="What are the baggage allowance rules?")
    top_k:   int   = Field(default=5, ge=1, le=20)

class RAGQueryResult(BaseModel):
    chunk_index:  int
    source_label: str
    content:      str
    score:        float
    document_id:  str

class RAGQueryResponse(BaseModel):
    query:    str
    agent_id: str
    results:  List[RAGQueryResult]
    count:    int


# ─── Generic responses ───────────────────────────────────────────────────────

class MessageResponse(BaseModel):
    message: str
    detail:  Optional[Any] = None

class HealthResponse(BaseModel):
    status:   str
    database: bool
    version:  str = "1.0.0"


# ─── Phase 2: Chat ───────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    """
    A single turn in a conversation.
    role must be 'user' or 'assistant'.
    """
    role:    str = Field(..., pattern=r'^(user|assistant|system)$', example="user")
    content: str = Field(..., min_length=1, example="What are your opening hours?")

class ChatRequest(BaseModel):
    """
    Request body for POST /api/v2/chat/{agent_id}.
    message  — the current user input.
    history  — previous conversation turns (oldest first).
    """
    message: str              = Field(..., min_length=1, max_length=4000, example="What are your opening hours?")
    history: List[ChatMessage] = Field(default_factory=list)
