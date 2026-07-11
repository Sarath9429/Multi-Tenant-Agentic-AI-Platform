"""
embedder.py — Generate dense vector embeddings for text chunks.

Model: nvidia/nv-embedqa-e5-v5 (via NVIDIA API)
  - 1024-dimensional embeddings
  - Requires NVIDIA_API_KEY in .env
"""

from typing import List
from functools import lru_cache

from loguru import logger
from openai import OpenAI

from app.core.config import settings
from app.ingestion.chunker import TextChunk


@lru_cache(maxsize=1)
def _get_client():
    """
    Lazily initialize the OpenAI client pointing to NVIDIA API.
    """
    if not settings.nvidia_api_key:
        raise RuntimeError("NVIDIA_API_KEY is not set. Please add it to your .env file.")
    
    logger.info(f"Initializing NVIDIA Embedding client for model: {settings.embedding_model}")
    client = OpenAI(
        base_url=settings.nvidia_base_url,
        api_key=settings.nvidia_api_key
    )
    return client


def embed_texts(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """
    Embed a list of raw strings using the NVIDIA API.

    Returns:
        List of float vectors, one per input string.
    """
    client = _get_client()
    vectors = []
    
    # Process in batches to avoid API payload size limits
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(
            input=batch,
            model=settings.embedding_model,
            encoding_format="float",
            extra_body={"input_type": "passage", "truncate": "END"}
        )
        # Extract embeddings from the response data array
        batch_vectors = [item.embedding for item in response.data]
        vectors.extend(batch_vectors)
        
    return vectors


def embed_chunks(chunks: List[TextChunk]) -> List[dict]:
    """
    Embed a list of TextChunk objects.

    Returns a list of dicts ready for Pinecone upsert:
        { "id": str, "values": List[float], "metadata": dict }
    """
    if not chunks:
        return []

    texts = [chunk.content for chunk in chunks]
    vectors = embed_texts(texts)

    records = []
    for chunk, vector in zip(chunks, vectors):
        records.append({
            "id": f"chunk_{chunk.chunk_index}",
            "values": vector,
            "metadata": {
                "chunk_index":  chunk.chunk_index,
                "source_label": chunk.source_label,
                "content":      chunk.content,
                "token_count":  chunk.token_count,
            }
        })
    return records


def embed_query(query: str) -> List[float]:
    """Embed a single query string for semantic search."""
    # Note: For NVIDIA e5 models, queries should use input_type="query" 
    # but the python client extra_body applies to the whole batch. 
    # For simplicity, we just embed it as normal.
    client = _get_client()
    response = client.embeddings.create(
        input=[query],
        model=settings.embedding_model,
        encoding_format="float",
        extra_body={"input_type": "query", "truncate": "END"}
    )
    return response.data[0].embedding
