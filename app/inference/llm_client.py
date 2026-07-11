"""
llm_client.py — LLaMA 3.1 70B streaming client via NVIDIA API.

Uses the OpenAI-compatible endpoint exposed by NVIDIA's inference API.
Supports both streaming (SSE token-by-token) and non-streaming modes.

The NVIDIA API is fully OpenAI-SDK-compatible, so we use the openai
library with a custom base_url pointing at NVIDIA's inference server.
"""

from typing import List, Dict, Generator, Optional
from openai import OpenAI
from loguru import logger

from app.core.config import settings


# ─── Client singleton ─────────────────────────────────────────────────────────

def _get_client() -> OpenAI:
    """
    Build an OpenAI client pointed at the NVIDIA inference API.
    NVIDIA's API is 100% OpenAI-SDK-compatible.
    """
    return OpenAI(
        api_key=settings.nvidia_api_key,
        base_url=settings.vllm_base_url,
    )


# ─── Streaming generation ─────────────────────────────────────────────────────

def stream_chat_completion(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> Generator[str, None, None]:
    """
    Stream a chat completion from LLaMA 3.1 70B via NVIDIA API.

    Args:
        messages:    OpenAI-style message list:
                     [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
        model:       Override the default model from settings.
        temperature: Sampling temperature (0 = deterministic, 1 = creative).
        max_tokens:  Maximum tokens to generate.

    Yields:
        str — individual text delta tokens as they arrive from the API.
              Yields "[DONE]" as the final sentinel when streaming ends.
              Yields "[ERROR]: <message>" on failure.
    """
    model_name = model or settings.vllm_model_name
    client = _get_client()

    logger.info(f"Starting streaming chat | model={model_name} | msgs={len(messages)}")

    try:
        stream = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

        yield "[DONE]"
        logger.info("Streaming chat completed.")

    except Exception as e:
        logger.error(f"LLM streaming error: {e}")
        yield f"[ERROR]: {str(e)}"


# ─── Non-streaming (for testing / internal use) ───────────────────────────────

def chat_completion(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> str:
    """
    Non-streaming chat completion. Returns the full response as a string.
    Used for testing and for tool-call processing where streaming isn't useful.
    """
    model_name = model or settings.vllm_model_name
    client = _get_client()

    logger.info(f"Non-streaming chat | model={model_name}")

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
    )
    return response.choices[0].message.content or ""
