"""
voice_client.py — Async Sarvam AI STT and TTS client wrappers.

Saaras v3 (STT) - accepts audio bytes, returns text transcript.
Bulbul V3 (TTS) - accepts text string, returns WAV audio bytes.

All calls are async-compatible for use inside FastAPI WebSocket handlers.
"""

import base64
import httpx
from loguru import logger

from app.core.config import settings


async def transcribe_audio(audio_bytes: bytes, language_code: str = "hi-IN") -> str:
    """
    Transcribe spoken audio to text using Sarvam Saaras v3.

    Args:
        audio_bytes: Raw audio bytes captured from browser MediaRecorder
                     (webm or wav format).
        language_code: BCP-47 code for the spoken language.
            Supported values:
            'hi-IN' → Hindi
            'ta-IN' → Tamil
            'te-IN' → Telugu
            'kn-IN' → Kannada
            'ml-IN' → Malayalam
            'mr-IN' → Marathi
            'bn-IN' → Bengali
            'gu-IN' → Gujarati
            'pa-IN' → Punjabi
            'en-IN' → English (Indian accent)

    Returns:
        Transcribed text string (empty string if inaudible).
    """
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            "https://api.sarvam.ai/speech-to-text",
            headers={"api-subscription-key": settings.sarvam_api_key},
            files={"file": ("audio.webm", audio_bytes, "audio/webm")},
            data={"language_code": language_code, "model": "saaras:v3"},
        )
        response.raise_for_status()
        transcript = response.json().get("transcript", "")
        logger.info(f"Saaras v3 transcript: '{transcript}'")
        return transcript


async def synthesize_speech(
    text: str,
    language_code: str = "hi-IN",
    speaker: str = "meera",
) -> bytes:
    """
    Convert text to speech using Sarvam Bulbul V3.

    Args:
        text: The text to speak aloud. Keep under 500 characters for best latency.
        language_code: BCP-47 code of the output language (same options as STT).
        speaker: Voice profile name. Choose based on use case:
            'meera'     → Female, warm and conversational (best for support bots)
            'pavithra'  → Female, formal and clear (best for IVR, airport)
            'maitreyi'  → Female, energetic (best for retail, e-commerce)
            'arvind'    → Male, authoritative (best for banking, government)
            'amol'      → Male, conversational (best for tech support)
            'arjun'     → Male, young and friendly (best for food, lifestyle apps)

    Returns:
        Raw WAV audio bytes to stream back to the browser.
    """
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            "https://api.sarvam.ai/text-to-speech",
            headers={
                "api-subscription-key": settings.sarvam_api_key,
                "Content-Type": "application/json",
            },
            json={
                "inputs": [text],
                "target_language_code": language_code,
                "speaker": speaker,
                "model": "bulbul:v3",
                "enable_preprocessing": True,
            },
        )
        response.raise_for_status()
        audio_b64 = response.json()["audios"][0]
        audio_bytes = base64.b64decode(audio_b64)
        logger.info(f"Bulbul V3 synthesized {len(audio_bytes)} bytes")
        return audio_bytes
