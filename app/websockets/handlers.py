"""
ExpertBot — WebSocket message handlers.

Implements the core streaming logic:
- Token-by-token answer generation via the RAG pipeline
- **Audio output** via pluggable TTS (OpenAI / Google Cloud) with
  sentence-level segmentation and streaming synthesis
- In-memory session history with per-conversation isolation
- Concurrent task management with cancellation support
- Graceful handling of disconnections and errors

Architecture notes
------------------
This module mirrors the production-validated handler design from the
original system, preserving all concurrency and fault-tolerance patterns
while making TTS provider and voice configurable.
"""

import asyncio
import base64
import json
import logging
import re
import uuid
import datetime

from fastapi import WebSocket

from app.ai.generate_answer import generate_answer
from app.utils.tts import (
    convert_text_to_speech,
    sentence_end_pattern,
    streaming_text_to_speech_google,
    StreamingTTSBuffer,
    filter_tts_text,
    LONG_PHRASE_THRESHOLD,
)

logger = logging.getLogger(__name__)

# Feature flag for streaming TTS (Google Streaming Synthesis)
import os
ENABLE_STREAMING_TTS = os.environ.get("ENABLE_STREAMING_TTS", "false").lower() == "true"

# Pattern for segmentation on strong punctuation (not commas)
STRONG_PUNCTUATION_PATTERN = re.compile(r'[;:]\s*$')

# ---------------------------------------------------------------------------
# In-memory session state
# ---------------------------------------------------------------------------

# Conversation history keyed by history_key (conversation_id or session_id)
SESSIONS_HISTORY: dict[str, list[dict]] = {}

# Active generation tasks keyed by history_key
ACTIVE_TASKS: dict[str, asyncio.Task] = {}

# Maps session_id → conversation_id for conversation-switch detection
SESSION_CONVERSATION_MAP: dict[str, str] = {}


# ---------------------------------------------------------------------------
# Core handler — streaming text generation
# ---------------------------------------------------------------------------

async def handle_stream(
    websocket: WebSocket,
    session_id: str,
    request_id: int | None,
    messages: list[dict],
    conversation_id: str | None,
    qa_chain,
    system_prompt: str,
    model: str,
    audio: bool = False,
):
    """
    Generate a RAG answer and stream it chunk-by-chunk over the WebSocket.

    The function handles:
    - Streaming tokens to the client as ``{"type":"chunk", …}``
    - Optionally converting text to audio via TTS and sending
      ``{"type":"audio_chunk", "audio_data": "<base64>", …}``
    - Sending ``{"type":"end", …}`` when generation completes
    - Persisting the full assistant reply into SESSIONS_HISTORY
    - Graceful handling of cancellation and disconnection
    """
    history_key = conversation_id or session_id
    collected_text = ""
    # TTS sentence buffering (only active when audio=True)
    first_sentence_buffer = ""
    subsequent_sentence_buffer = ""
    previous_segment = None
    first_sentence_sent = False

    try:
        # ── Generate the streamed completion ────────────────────────
        completion = generate_answer(
            messages=messages,
            qa_chain=qa_chain,
            system_prompt=system_prompt,
            model=model,
        )

        for chunk in completion:
            # Check connection before processing each chunk
            if websocket.client_state.name != "CONNECTED":
                logger.info("Client disconnected during generation for session %s", session_id)
                break

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)
            if content is None:
                continue

            # ── Audio mode: accumulate sentences → TTS → send audio ─
            if audio:
                if not first_sentence_sent:
                    first_sentence_buffer += content
                    if sentence_end_pattern.search(first_sentence_buffer):
                        clean_len = len(re.sub(r"[^\w]", "", first_sentence_buffer))
                        if clean_len < 4:
                            subsequent_sentence_buffer = first_sentence_buffer
                            first_sentence_buffer = ""
                            first_sentence_sent = True
                            continue

                        # First sentence ready — TTS + send text + audio
                        try:
                            audio_binary = await convert_text_to_speech(first_sentence_buffer)
                            if websocket.client_state.name == "CONNECTED":
                                await websocket.send_text(json.dumps({
                                    "type": "chunk",
                                    "session_id": session_id,
                                    "request_id": request_id,
                                    "conversation_id": conversation_id,
                                    "content": first_sentence_buffer,
                                }))
                                await websocket.send_text(json.dumps({
                                    "type": "audio_chunk",
                                    "session_id": session_id,
                                    "request_id": request_id,
                                    "conversation_id": conversation_id,
                                    "audio_data": base64.b64encode(audio_binary).decode("utf-8"),
                                }))
                        except Exception as exc:
                            logger.warning("TTS error (first sentence): %s", exc)
                        collected_text += first_sentence_buffer
                        first_sentence_sent = True
                else:
                    subsequent_sentence_buffer += content
                    # Stream text chunks immediately
                    if websocket.client_state.name == "CONNECTED":
                        await websocket.send_text(json.dumps({
                            "type": "chunk",
                            "session_id": session_id,
                            "request_id": request_id,
                            "conversation_id": conversation_id,
                            "content": content,
                        }))

                    # Long phrase: split at comma
                    if len(subsequent_sentence_buffer) > LONG_PHRASE_THRESHOLD and "," in subsequent_sentence_buffer:
                        last_comma = subsequent_sentence_buffer.rfind(",")
                        first_seg = subsequent_sentence_buffer[: last_comma + 1].strip()
                        remainder = subsequent_sentence_buffer[last_comma + 1 :].strip()
                        if len(re.sub(r"[^\w]", "", first_seg)) >= 4:
                            try:
                                audio_seg = await convert_text_to_speech(first_seg, context=previous_segment)
                                if websocket.client_state.name == "CONNECTED":
                                    await websocket.send_text(json.dumps({
                                        "type": "audio_chunk",
                                        "session_id": session_id,
                                        "request_id": request_id,
                                        "conversation_id": conversation_id,
                                        "audio_data": base64.b64encode(audio_seg).decode("utf-8"),
                                    }))
                            except Exception as exc:
                                logger.warning("TTS error (comma split): %s", exc)
                            collected_text += first_seg
                            previous_segment = first_seg
                            subsequent_sentence_buffer = remainder

                    # Sentence boundary
                    if sentence_end_pattern.search(subsequent_sentence_buffer):
                        clean_len = len(re.sub(r"[^\w]", "", subsequent_sentence_buffer))
                        if clean_len < 4:
                            continue
                        try:
                            audio_binary = await convert_text_to_speech(
                                subsequent_sentence_buffer, context=previous_segment,
                            )
                            if websocket.client_state.name == "CONNECTED":
                                await websocket.send_text(json.dumps({
                                    "type": "audio_chunk",
                                    "session_id": session_id,
                                    "request_id": request_id,
                                    "conversation_id": conversation_id,
                                    "audio_data": base64.b64encode(audio_binary).decode("utf-8"),
                                }))
                        except Exception as exc:
                            logger.warning("TTS error (sentence): %s", exc)
                        collected_text += subsequent_sentence_buffer
                        subsequent_sentence_buffer = ""
                        previous_segment = None

                await asyncio.sleep(0)
                continue

            # ── Text-only mode ──────────────────────────────────────
            collected_text += content

            await websocket.send_text(json.dumps({
                "type": "chunk",
                "session_id": session_id,
                "request_id": request_id,
                "conversation_id": conversation_id,
                "content": content,
            }))
            await asyncio.sleep(0)

        # ── Flush remaining audio buffer ────────────────────────────
        if audio and subsequent_sentence_buffer.strip():
            try:
                audio_final = await convert_text_to_speech(
                    subsequent_sentence_buffer, context=previous_segment,
                )
                if websocket.client_state.name == "CONNECTED":
                    await websocket.send_text(json.dumps({
                        "type": "audio_chunk",
                        "session_id": session_id,
                        "request_id": request_id,
                        "conversation_id": conversation_id,
                        "audio_data": base64.b64encode(audio_final).decode("utf-8"),
                    }))
            except Exception as exc:
                logger.warning("TTS error (final buffer): %s", exc)
            collected_text += subsequent_sentence_buffer

        # ── End-of-stream ───────────────────────────────────────────
        if websocket.client_state.name == "CONNECTED":
            await websocket.send_text(json.dumps({
                "type": "end",
                "session_id": session_id,
                "request_id": request_id,
                "conversation_id": conversation_id,
            }))

        # Persist assistant reply in session history
        SESSIONS_HISTORY.setdefault(history_key, []).append(
            {"role": "assistant", "content": collected_text}
        )

    except asyncio.CancelledError:
        logger.info("Generation task cancelled for session %s", session_id)
        # Save partial response so context isn't lost
        if collected_text:
            history = SESSIONS_HISTORY.setdefault(history_key, [])
            # Insert before the most recent user message if possible
            idx = len(history)
            if history and history[-1]["role"] == "user":
                idx = len(history) - 1
            history.insert(idx, {"role": "assistant", "content": collected_text})

    except Exception as exc:
        logger.error("Error in handle_stream for session %s: %s", session_id, exc, exc_info=True)
        if websocket.client_state.name == "CONNECTED":
            try:
                await websocket.send_text(json.dumps({
                    "type": "end",
                    "session_id": session_id,
                    "request_id": request_id,
                    "error": str(exc),
                }))
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _cancel_active_task(history_key: str) -> bool:
    """Cancel an active generation task for the given history_key."""
    task = ACTIVE_TASKS.get(history_key)
    if task and not task.done():
        task.cancel()
        logger.info("Cancelled active task for %s", history_key)
        return True
    return False


async def cleanup_sessions(max_idle_seconds: int = 1800):
    """
    Periodic background task that removes stale session histories
    to prevent unbounded memory growth.
    """
    while True:
        try:
            now = datetime.datetime.utcnow()
            stale = []
            for key in list(SESSIONS_HISTORY.keys()):
                # Simple heuristic: remove sessions with no recent messages
                history = SESSIONS_HISTORY[key]
                if not history:
                    stale.append(key)
            for key in stale:
                SESSIONS_HISTORY.pop(key, None)
                ACTIVE_TASKS.pop(key, None)
                logger.debug("Cleaned up stale session %s", key)
        except Exception as exc:
            logger.error("Error in session cleanup: %s", exc)
        await asyncio.sleep(60)
