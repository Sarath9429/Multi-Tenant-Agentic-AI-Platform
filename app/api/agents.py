"""
agents.py — Agent configuration CRUD endpoints.

An Agent is the AI persona owned by a tenant.
It holds the system_prompt, tools_config, and optional lora_adapter.

Routes:
    POST   /agents/           Create agent
    GET    /agents/           List all agents for tenant
    GET    /agents/{id}       Get single agent
    PATCH  /agents/{id}       Update agent config
    DELETE /agents/{id}       Delete agent + all its documents
"""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List

from app.core.database import get_db
from app.core.auth import get_current_tenant
from app.models.models import Tenant, Agent, AgentStatus
from app.models.schemas import (
    AgentCreate, AgentUpdate, AgentResponse, MessageResponse
)

router = APIRouter(prefix="/agents", tags=["Agents"])


def _get_agent_or_404(agent_id: str, tenant_id: str, db: Session) -> Agent:
    """Helper: fetch agent by ID scoped to the current tenant."""
    agent = db.query(Agent).filter(
        Agent.id == agent_id,
        Agent.tenant_id == tenant_id,
    ).first()
    if not agent:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Agent '{agent_id}' not found",
        )
    return agent


# ─── Create ───────────────────────────────────────────────────────────────────

@router.post("/", response_model=AgentResponse, status_code=status.HTTP_201_CREATED)
def create_agent(
    payload: AgentCreate,
    tenant: Tenant  = Depends(get_current_tenant),
    db:     Session = Depends(get_db),
):
    """
    Create a new AI agent for the authenticated tenant.

    The system_prompt is the core of the agent's identity.
    Example for an airport concierge:
        "You are a helpful concierge for Heathrow Terminal 5.
         Always respond politely. Only answer questions about airport services."
    """
    agent = Agent(
        tenant_id=tenant.id,
        name=payload.name,
        description=payload.description,
        system_prompt=payload.system_prompt,
        tools_config=payload.tools_config or [],
        lora_adapter=payload.lora_adapter,
        status=AgentStatus.DRAFT,
    )
    db.add(agent)
    db.commit()
    db.refresh(agent)
    return agent


# ─── List ─────────────────────────────────────────────────────────────────────

@router.get("/", response_model=List[AgentResponse])
def list_agents(
    tenant: Tenant  = Depends(get_current_tenant),
    db:     Session = Depends(get_db),
):
    """Return all agents owned by the authenticated tenant."""
    return db.query(Agent).filter(Agent.tenant_id == tenant.id).all()


# ─── Get single ───────────────────────────────────────────────────────────────

@router.get("/{agent_id}", response_model=AgentResponse)
def get_agent(
    agent_id: str,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    return _get_agent_or_404(agent_id, tenant.id, db)


# ─── Update ───────────────────────────────────────────────────────────────────

@router.patch("/{agent_id}", response_model=AgentResponse)
def update_agent(
    agent_id: str,
    payload:  AgentUpdate,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """
    Partial update of agent configuration.
    Only provided fields are updated (PATCH semantics).
    """
    agent = _get_agent_or_404(agent_id, tenant.id, db)

    update_data = payload.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(agent, field, value)

    db.commit()
    db.refresh(agent)
    return agent


# ─── Activate / Pause ────────────────────────────────────────────────────────

@router.post("/{agent_id}/activate", response_model=AgentResponse)
def activate_agent(
    agent_id: str,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """Set agent status to ACTIVE — makes it available for live inference."""
    agent = _get_agent_or_404(agent_id, tenant.id, db)
    agent.status = AgentStatus.ACTIVE
    db.commit()
    db.refresh(agent)
    return agent


# ─── Delete ───────────────────────────────────────────────────────────────────

@router.delete("/{agent_id}", response_model=MessageResponse)
def delete_agent(
    agent_id: str,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """
    Delete an agent and all its associated documents and chunks.
    Cascade delete is handled by SQLAlchemy relationship config.

    Note: This does NOT delete Pinecone vectors — call the
    /documents/{id} DELETE endpoint first for clean vector removal.
    """
    agent = _get_agent_or_404(agent_id, tenant.id, db)
    db.delete(agent)
    db.commit()
    return {"message": f"Agent '{agent.name}' deleted successfully."}
