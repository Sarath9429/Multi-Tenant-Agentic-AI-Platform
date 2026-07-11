"""
voice.py — Real-time voice WebSocket endpoint.

URL: ws://localhost:8080/api/v2/voice/{agent_id}?token=<jwt>

WebSocket Message Protocol (Browser ↔ Server):

INBOUND (Browser → Server):
  { "event": "audio_chunk",  "data": "<base64 audio>", "language": "hi-IN" }
  { "event": "end_of_speech" }

OUTBOUND (Server → Browser):
  { "event": "transcript",   "text": "What is your menu?" }
  { "event": "tool_start",   "tool_name": "search_knowledge_base" }
  { "event": "tool_result",  "tool_name": "...", "content": "..." }
  { "event": "audio_chunk",  "data": "<base64 audio>" }
  { "event": "response_end" }
  { "event": "error",        "message": "..." }

Authentication: JWT passed as `?token=<jwt>` query parameter.
"""

import json
import base64

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from sqlalchemy.orm import Session
from loguru import logger

from app.core.database import get_db
from app.core.auth import decode_token
from app.models.models import Agent, Tenant
from app.inference.voice_client import transcribe_audio, synthesize_speech
from app.inference.agent_manager import run_chat_pipeline
from app.core.config import settings

router = APIRouter(prefix="/voice", tags=["Voice (Phase 2)"])

# Maximum audio buffer size (5 MB) to prevent memory issues
MAX_AUDIO_BUFFER_BYTES = 5 * 1024 * 1024


# ─── Speaker selection ────────────────────────────────────────────────────────

def _pick_speaker(agent_name: str) -> str:
    """Choose the best Bulbul V3 voice profile based on agent vertical."""
    name = agent_name.lower()
    if any(k in name for k in ["restaurant", "food", "cafe"]):
        return "arjun"       # Friendly, young
    elif any(k in name for k in ["airport", "airline", "flight"]):
        return "pavithra"    # Formal, clear
    elif any(k in name for k in ["bank", "finance", "government"]):
        return "arvind"      # Authoritative
    elif any(k in name for k in ["hospital", "clinic", "health"]):
        return "meera"       # Warm, empathetic
    else:
        return "meera"       # Default: warm conversational


# ─── Helper: send JSON over WebSocket ─────────────────────────────────────────

async def _send(ws: WebSocket, payload: dict) -> None:
    await ws.send_text(json.dumps(payload))


# ─── Voice WebSocket endpoint ─────────────────────────────────────────────────

@router.websocket("/{agent_id}")
async def voice_endpoint(
    websocket: WebSocket,
    agent_id: str,
    db: Session = Depends(get_db),
):
    """
    Real-time voice-to-voice WebSocket endpoint.

    Pipeline per turn:
      1. Browser streams audio chunks → server buffers them.
      2. Browser sends `end_of_speech` → server runs STT (Saaras v3).
      3. Transcript is forwarded to the LangGraph agent pipeline.
      4. Agent text response is converted to speech (Bulbul V3).
      5. WAV audio is base64-encoded and sent back to the browser.
    """
    await websocket.accept()
    logger.info(f"Voice WebSocket connected | agent={agent_id}")

    # ── Check Sarvam API key is configured ────────────────────────────────────
    if not settings.sarvam_api_key or settings.sarvam_api_key == "your_sarvam_key_here":
        await _send(websocket, {
            "event": "error",
            "message": "Voice is not configured: SARVAM_API_KEY is missing. Please set it in your .env file.",
        })
        await websocket.close(code=4002)
        return

    # ── Auth: token as query parameter ────────────────────────────────────────
    token = websocket.query_params.get("token")
    if not token:
        await _send(websocket, {
            "event": "error",
            "message": "Missing auth token. Append ?token=<jwt> to the WebSocket URL.",
        })
        await websocket.close(code=4001)
        return

    # Decode JWT and extract tenant_id
    try:
        payload = decode_token(token)
        tenant_id = payload.get("tenant_id")
        if not tenant_id:
            raise ValueError("token missing tenant_id claim")
    except Exception as exc:
        await _send(websocket, {"event": "error", "message": f"Invalid token: {exc}"})
        await websocket.close(code=4001)
        return

    # Verify tenant is active
    tenant = db.query(Tenant).filter(
        Tenant.id == tenant_id,
        Tenant.is_active == True,
    ).first()
    if not tenant:
        await _send(websocket, {"event": "error", "message": "Tenant not found or deactivated."})
        await websocket.close(code=4003)
        return

    logger.info(f"Voice WS authenticated | tenant={tenant_id} | agent={agent_id}")

    # ── Session state ─────────────────────────────────────────────────────────
    audio_buffer: bytearray = bytearray()
    conversation_history: list = []
    language: str = "hi-IN"

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            event = msg.get("event")

            # ── Accumulate audio chunks from the browser ───────────────────────
            if event == "audio_chunk":
                language = msg.get("language", "hi-IN")
                chunk_b64 = msg.get("data", "")
                if chunk_b64:
                    chunk_bytes = base64.b64decode(chunk_b64)
                    # Enforce buffer size limit to prevent OOM
                    if len(audio_buffer) + len(chunk_bytes) > MAX_AUDIO_BUFFER_BYTES:
                        await _send(websocket, {
                            "event": "error",
                            "message": "Audio recording too long. Please keep it under 30 seconds.",
                        })
                        audio_buffer.clear()
                        continue
                    audio_buffer.extend(chunk_bytes)

            # ── User finished speaking: run the full STT → Agent → TTS pipeline ─
            elif event == "end_of_speech":
                if not audio_buffer:
                    await _send(websocket, {
                        "event": "error",
                        "message": "No audio received before end_of_speech.",
                    })
                    continue

                # STEP A: Speech → Text via Saaras v3
                try:
                    transcript = await transcribe_audio(bytes(audio_buffer), language_code=language)
                except Exception as exc:
                    logger.error(f"STT error: {exc}")
                    await _send(websocket, {"event": "error", "message": f"Speech-to-text failed: {exc}"})
                    audio_buffer.clear()
                    continue

                audio_buffer.clear()

                if not transcript.strip():
                    await _send(websocket, {
                        "event": "error",
                        "message": "Could not understand audio. Please speak clearly and try again.",
                    })
                    continue

                # Echo transcript back to the browser
                await _send(websocket, {"event": "transcript", "text": transcript})

                # STEP B: Run LangGraph agent pipeline (async)
                full_response_text = ""
                try:
                    async for event_json in run_chat_pipeline(
                        agent_id=agent_id,
                        tenant_id=str(tenant_id),
                        user_message=transcript,
                        history=conversation_history,
                        db=db,
                    ):
                        event_data = json.loads(event_json)
                        ev_type = event_data.get("type")

                        if ev_type == "tool_start":
                            await _send(websocket, {
                                "event": "tool_start",
                                "tool_name": event_data.get("tool_name"),
                            })
                        elif ev_type == "tool_result":
                            await _send(websocket, {
                                "event": "tool_result",
                                "tool_name": event_data.get("tool_name"),
                                "content": event_data.get("content", ""),
                            })
                        elif ev_type == "token":
                            full_response_text += event_data.get("content", "")
                        elif ev_type == "error":
                            await _send(websocket, {
                                "event": "error",
                                "message": event_data.get("content", "Agent error"),
                            })
                except Exception as exc:
                    logger.error(f"Agent pipeline error: {exc}")
                    await _send(websocket, {"event": "error", "message": f"Agent error: {exc}"})
                    continue

                if not full_response_text.strip():
                    await _send(websocket, {
                        "event": "error",
                        "message": "Agent returned an empty response.",
                    })
                    await _send(websocket, {"event": "response_end"})
                    continue

                # STEP C: Text → Speech via Bulbul V3
                try:
                    agent_obj = db.query(Agent).filter(Agent.id == agent_id).first()
                    speaker = _pick_speaker(agent_obj.name if agent_obj else "")
                    audio_bytes = await synthesize_speech(
                        text=full_response_text,
                        language_code=language,
                        speaker=speaker,
                    )
                    await _send(websocket, {
                        "event": "audio_chunk",
                        "data": base64.b64encode(audio_bytes).decode("utf-8"),
                    })
                except Exception as exc:
                    logger.error(f"TTS error: {exc}")
                    await _send(websocket, {"event": "error", "message": f"Text-to-speech failed: {exc}"})

                # Update rolling conversation memory (last 10 turns = 20 messages)
                conversation_history.append({"role": "user", "content": transcript})
                conversation_history.append({"role": "assistant", "content": full_response_text})
                conversation_history = conversation_history[-20:]

                await _send(websocket, {"event": "response_end"})

            else:
                logger.warning(f"Voice WS: unknown event '{event}' — ignoring")

    except WebSocketDisconnect:
        logger.info(f"Voice WebSocket disconnected | agent={agent_id} | tenant={tenant_id}")
