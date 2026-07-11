"""
vector_store.py — Pinecone client wrapper.

Key design decisions:
  1. Namespace-per-tenant isolation: every upsert and query is scoped
     to a Pinecone namespace keyed by tenant_id. Vectors from tenant A
     are structurally unreachable by tenant B.

  2. Agent-level metadata filtering: within a tenant namespace, vectors
     carry an `agent_id` metadata field. Queries filter by agent_id so
     retrieval only returns chunks from the correct agent's knowledge base.

  3. Batch upsert: Pinecone recommends batches of 100 vectors max.
     The upsert_vectors() function handles batching automatically.
"""

from typing import List, Dict, Any
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec
from loguru import logger

from app.core.config import settings


# ─── Client singleton ────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_pinecone_index():
    """
    Initialize Pinecone client and return the index.
    Creates the index if it does not exist.
    """
    pc = Pinecone(api_key=settings.pinecone_api_key)

    existing = [idx.name for idx in pc.list_indexes()]
    if settings.pinecone_index_name not in existing:
        logger.info(f"Creating Pinecone index: {settings.pinecone_index_name}")
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=settings.embedding_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        logger.info("Pinecone index created.")
    else:
        logger.info(f"Using existing Pinecone index: {settings.pinecone_index_name}")

    return pc.Index(settings.pinecone_index_name)


# ─── Namespace helper ─────────────────────────────────────────────────────────

def _namespace(tenant_id: str) -> str:
    """
    Derive a Pinecone namespace from a tenant_id.
    All vectors for a tenant live in this namespace.
    """
    return f"tenant_{tenant_id}"


# ─── Core operations ──────────────────────────────────────────────────────────

def upsert_vectors(
    tenant_id: str,
    agent_id: str,
    document_id: str,
    records: List[dict],   # Output of embedder.embed_chunks()
    batch_size: int = 100,
) -> int:
    """
    Upsert embedding records into Pinecone.

    Prefixes each vector ID with `{document_id}_{chunk_id}` to ensure
    uniqueness across documents within the same tenant namespace.
    Injects tenant_id, agent_id, document_id into metadata for filtering.

    Returns:
        Total number of vectors upserted.
    """
    if not records:
        return 0

    index = _get_pinecone_index()
    namespace = _namespace(tenant_id)

    # Enrich each record with IDs and metadata
    vectors = []
    for rec in records:
        vectors.append({
            "id": f"{document_id}_{rec['id']}",
            "values": rec["values"],
            "metadata": {
                **rec["metadata"],
                "tenant_id":   tenant_id,
                "agent_id":    agent_id,
                "document_id": document_id,
            }
        })

    # Batch upsert (Pinecone limit: 100 vectors per call)
    total = 0
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i: i + batch_size]
        index.upsert(vectors=batch, namespace=namespace)
        total += len(batch)
        logger.debug(f"Upserted batch {i // batch_size + 1}: {len(batch)} vectors")

    logger.info(f"Upserted {total} vectors | tenant={tenant_id} agent={agent_id} doc={document_id}")
    return total


def query_vectors(
    tenant_id: str,
    agent_id: str,
    query_vector: List[float],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Semantic search within a tenant+agent namespace.

    Args:
        tenant_id:    Scopes the namespace.
        agent_id:     Metadata filter — only returns chunks from this agent.
        query_vector: Embedded query (from embedder.embed_query()).
        top_k:        Number of results to return.

    Returns:
        List of match dicts, each containing:
            {
                "id":       str,           # Vector ID
                "score":    float,         # Cosine similarity [0, 1]
                "content":  str,           # Chunk text
                "metadata": dict,          # Full metadata dict
            }
    """
    index = _get_pinecone_index()
    namespace = _namespace(tenant_id)

    result = index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
        filter={"agent_id": {"$eq": agent_id}},  # Agent-level isolation
    )

    matches = []
    for match in result.matches:
        matches.append({
            "id":       match.id,
            "score":    match.score,
            "content":  match.metadata.get("content", ""),
            "metadata": match.metadata,
        })

    return matches


def delete_document_vectors(
    tenant_id: str,
    document_id: str,
) -> None:
    """
    Delete all vectors belonging to a specific document.
    Called when a document is deleted or re-indexed.

    Uses metadata filter: document_id == document_id
    """
    index = _get_pinecone_index()
    namespace = _namespace(tenant_id)

    try:
        index.delete(
            filter={"document_id": {"$eq": document_id}},
            namespace=namespace,
        )
        logger.info(f"Deleted vectors for document {document_id} from namespace {namespace}")
    except Exception as e:
        # Pinecone Serverless may not support metadata-filter deletes,
        # or the document may have never been indexed (FAILED status).
        # Either way, don't block document deletion from the DB.
        logger.warning(f"Could not delete vectors for document {document_id}: {e}")


def get_index_stats(tenant_id: str) -> dict:
    """Return vector count statistics for a tenant's namespace."""
    index = _get_pinecone_index()
    stats = index.describe_index_stats()
    namespace = _namespace(tenant_id)
    ns_stats = stats.namespaces.get(namespace, {})
    return {
        "namespace": namespace,
        "vector_count": getattr(ns_stats, "vector_count", 0),
    }
