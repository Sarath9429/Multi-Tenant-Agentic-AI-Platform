"""
rag.py — RAG query endpoint for testing retrieval quality.

This endpoint lets you test the semantic search layer independently
before connecting the full LLM pipeline (Phase 2).

Routes:
    POST /agents/{agent_id}/rag/query   Semantic search over agent's knowledge base
    GET  /agents/{agent_id}/rag/stats   Vector index stats for the agent
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.auth import get_current_tenant
from app.models.models import Tenant, Agent
from app.models.schemas import RAGQueryRequest, RAGQueryResponse, RAGQueryResult
from app.ingestion.embedder import embed_query
from app.rag.vector_store import query_vectors, get_index_stats

router = APIRouter(tags=["RAG"])


def _get_agent_or_404(agent_id: str, tenant_id: str, db: Session) -> Agent:
    agent = db.query(Agent).filter(
        Agent.id == agent_id,
        Agent.tenant_id == tenant_id,
    ).first()
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")
    return agent


# ─── Semantic query ───────────────────────────────────────────────────────────

@router.post("/agents/{agent_id}/rag/query", response_model=RAGQueryResponse)
def rag_query(
    agent_id: str,
    payload:  RAGQueryRequest,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """
    Run a semantic search query against the agent's knowledge base.

    Steps:
        1. Embed the query using the same model used during indexing
        2. Query Pinecone with tenant_id namespace + agent_id filter
        3. Return ranked chunks with similarity scores

    Use this endpoint to:
        - Verify documents are indexed correctly
        - Tune top_k for quality vs latency
        - Debug retrieval misses before connecting the LLM
    """
    _get_agent_or_404(agent_id, tenant.id, db)

    # Step 1: Embed query
    query_vector = embed_query(payload.query)

    # Step 2: Semantic search
    matches = query_vectors(
        tenant_id=tenant.id,
        agent_id=agent_id,
        query_vector=query_vector,
        top_k=payload.top_k,
    )

    # Step 3: Format results
    results = [
        RAGQueryResult(
            chunk_index=m["metadata"].get("chunk_index", 0),
            source_label=m["metadata"].get("source_label", ""),
            content=m["content"],
            score=round(m["score"], 4),
            document_id=m["metadata"].get("document_id", ""),
        )
        for m in matches
    ]

    return RAGQueryResponse(
        query=payload.query,
        agent_id=agent_id,
        results=results,
        count=len(results),
    )


# ─── Index stats ──────────────────────────────────────────────────────────────

@router.get("/agents/{agent_id}/rag/stats")
def rag_stats(
    agent_id: str,
    tenant:   Tenant  = Depends(get_current_tenant),
    db:       Session = Depends(get_db),
):
    """
    Return Pinecone vector count for this tenant.
    Useful to confirm indexing completed successfully.
    """
    _get_agent_or_404(agent_id, tenant.id, db)
    stats = get_index_stats(tenant_id=tenant.id)
    return {
        "agent_id":     agent_id,
        "tenant_id":    tenant.id,
        "vector_store": stats,
    }
