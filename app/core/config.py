"""
config.py — Central settings loader.
Reads from environment variables or .env file.
All other modules import `settings` from here — never use os.getenv directly.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    # App
    app_name: str = "MultiTenantAgentPlatform"
    app_env: str = "development"
    secret_key: str = "change-me-in-production"

    # Database
    database_url: str = "postgresql://postgres:Sarath@localhost:5432/agent_platform"

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_environment: str = "us-east-1-aws"
    pinecone_index_name: str = "agent-platform"

    # NVIDIA API
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    # Embeddings
    embedding_model: str = "nvidia/nv-embedqa-e5-v5"
    embedding_dim: int = 1024

    # vLLM / Text Generation (Phase 2)
    vllm_base_url: str = "https://integrate.api.nvidia.com/v1"
    vllm_model_name: str = "meta/llama-3.1-70b-instruct"

    # LangChain / LangGraph (Phase 1)
    langchain_model_name: str = "meta/llama-3.1-70b-instruct"

    # Sarvam AI (Phase 2)
    sarvam_api_key: str = ""

    # Chunking
    chunk_size: int = 300
    chunk_overlap: int = 50

    # Uploads
    upload_dir: str = "data/uploads"
    max_upload_mb: int = 50

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance — instantiated once per process."""
    return Settings()


# Module-level singleton for convenience imports
settings = get_settings()
