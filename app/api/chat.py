"""
chat.py — Live AI chat endpoint (Phase 1 — LangGraph Tool-Calling).

Exposes:
    POST /api/v2/chat/{agent_id}

Returns a Server-Sent Events (SSE) stream so the browser receives
structured JSON events one-by-one as they come from the LangGraph pipeline.

SSE event types (each line is: data: <json>\\n\\n):
    data: {"type": "tool_start",  "tool_name": "create_booking"}
    data: {"type": "tool_result", "tool_name": "create_booking", "content": "..."}
    data: {"type": "token",       "content": "H"}
    data: {"type": "done"}
    data: {"type": "error",       "content": "..."}

Authentication: Bearer JWT (same as all Phase 1 endpoints).
"""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import AsyncGenerator

from app.core.database import get_db
from app.core.auth import get_current_tenant
from app.models.models import Tenant
from app.models.schemas import ChatRequest
from app.inference.agent_manager import run_chat_pipeline

router = APIRouter(prefix="/chat", tags=["Chat (Phase 1 — Tool-Calling)"])


# ─── SSE generator wrapper ────────────────────────────────────────────────────

async def _sse_generator(event_stream: AsyncGenerator[str, None]) -> AsyncGenerator[str, None]:
    """
    Wrap structured JSON events from the LangGraph pipeline into SSE format.

    Each event_json is already a JSON string (from run_chat_pipeline).
    We just prefix it with 'data: ' and append the required double newline.

    Browser receives lines like:
        data: {"type": "tool_start",  "tool_name": "create_booking"}\\n\\n
        data: {"type": "token",       "content": "H"}\\n\\n
        data: {"type": "done"}\\n\\n
    """
    async for event_json in event_stream:
        yield f"data: {event_json}\n\n"



# ─── Chat endpoint ────────────────────────────────────────────────────────────

@router.post("/{agent_id}", summary="Live streaming chat with an agent")
async def chat(
    agent_id: str,
    payload:  ChatRequest,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """
    Send a message to an AI agent and receive a streaming response.

    The response is a **Server-Sent Events (SSE)** stream where each event
    is a JSON object describing what the agent is doing:

    - `{"type": "tool_start",  "tool_name": "create_booking"}` — agent is calling a tool
    - `{"type": "tool_result", "tool_name": "...", "content": "..."}` — tool result
    - `{"type": "token",       "content": "H"}` — a single token from the final answer
    - `{"type": "done"}` — stream finished
    - `{"type": "error",       "content": "..."}` — error occurred

    **Example request:**
    ```json
    {
      "message": "I want to book a table for 2 on 2026-07-10 at 8 PM",
      "history": [
        {"role": "user",      "content": "Hi!"},
        {"role": "assistant", "content": "Hello! How can I help you today?"}
      ]
    }
    ```
    """
    if not payload.message.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Message cannot be empty.",
        )

    # Run the full LangGraph agentic pipeline and stream structured events
    event_stream = run_chat_pipeline(
        agent_id=agent_id,
        tenant_id=str(tenant.id),
        user_message=payload.message,
        history=[m.model_dump() for m in payload.history],
        db=db,
    )

    return StreamingResponse(
        _sse_generator(event_stream),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # Disable nginx buffering for SSE
        },
    )
