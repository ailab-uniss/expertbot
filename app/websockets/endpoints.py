"""
ExpertBot — WebSocket endpoints.

Implements a persistent WebSocket connection for real-time
conversational RAG with the following protocol:

1. **Auth handshake** — first message must be ``{"type": "auth", "api_key": "…"}``
2. **Load history** — optionally ``{"type": "load_history", "conversation_id": "…", "history": [...]}``
3. **Chat messages** — ``{"type": "message", "session_id": "…", "user_message": "…", "conversation_id": "…"}``
4. **Cancel** — ``{"type": "control", "command": "CANCEL", "session_id": "…"}``
5. **Delete history** — ``{"type": "delete_history", "conversation_id": "…"}``

The server responds with:
- ``{"type": "auth_ok"}`` / ``{"type": "auth_fail", …}``
- ``{"type": "chunk", "content": "…", …}`` — streamed tokens
- ``{"type": "end", …}`` — generation complete
- ``{"type": "history_loaded", …}`` / ``{"type": "history_deleted", …}``
- ``{"type": "cancel_ok", …}``

Design notes
------------
This is a faithful, domain-agnostic port of the production WebSocket
architecture (≈1 300 lines in the original).  The core concurrency
patterns — ``ACTIVE_TASKS``, ``SESSION_CONVERSATION_MAP``,
conversation-switch detection, and graceful cancellation — are preserved.
"""

import asyncio
import json
import logging

from fastapi import WebSocket, WebSocketDisconnect

from app.auth import ws_authenticate
from app.websockets.handlers import (
    handle_stream,
    SESSIONS_HISTORY,
    SESSION_CONVERSATION_MAP,
    ACTIVE_TASKS,
    _cancel_active_task,
)

logger = logging.getLogger(__name__)

# WebSocket idle timeout (seconds)
WS_TIMEOUT = 300.0


async def websocket_chat_endpoint(websocket: WebSocket, qa_chain, settings):
    """
    Full-duplex WebSocket endpoint for streaming RAG chat.

    Parameters
    ----------
    qa_chain : ConversationalChain
        The history-aware retrieval chain.
    settings : Settings
        Application settings (provides system_prompt, model, etc.).
    """
    logger.info("WebSocket connection attempt on /ws/chat")
    try:
        await websocket.accept()
    except Exception as exc:
        logger.error("Failed to accept WebSocket: %s", exc)
        return

    # ── Authentication ──────────────────────────────────────────────
    try:
        _caller = await ws_authenticate(websocket)
    except ValueError:
        return  # socket already closed inside ws_authenticate

    # ── Main message loop ───────────────────────────────────────────
    try:
        # Read the first real message (may be load_history or a chat msg)
        raw = await asyncio.wait_for(websocket.receive_text(), timeout=WS_TIMEOUT)
        request = json.loads(raw)
    except (asyncio.TimeoutError, WebSocketDisconnect, Exception) as exc:
        logger.info("Connection closed before first message: %s", exc)
        return

    while True:
        try:
            msg_type = request.get("type", "message")

            # ── Load conversation history from client ───────────────
            if msg_type == "load_history":
                conversation_id = request.get("conversation_id")
                history = request.get("history", [])
                if conversation_id:
                    SESSIONS_HISTORY[conversation_id] = history
                    logger.info(
                        "Loaded %d messages for conversation %s",
                        len(history), conversation_id,
                    )
                await websocket.send_text(json.dumps({
                    "type": "history_loaded",
                    "conversation_id": conversation_id,
                    "message_count": len(history),
                }))
                request = json.loads(
                    await asyncio.wait_for(websocket.receive_text(), timeout=WS_TIMEOUT)
                )
                continue

            # ── Delete history ──────────────────────────────────────
            if msg_type == "delete_history":
                cid = request.get("conversation_id")
                if cid and cid in SESSIONS_HISTORY:
                    del SESSIONS_HISTORY[cid]
                    logger.info("Deleted in-memory history for %s", cid)
                await websocket.send_text(json.dumps({
                    "type": "history_deleted",
                    "conversation_id": cid,
                }))
                request = json.loads(
                    await asyncio.wait_for(websocket.receive_text(), timeout=WS_TIMEOUT)
                )
                continue

            # ── Cancel active generation ────────────────────────────
            if msg_type == "control" and request.get("command") == "CANCEL":
                sid = request.get("session_id", "")
                active_cid = SESSION_CONVERSATION_MAP.get(sid)
                history_key = active_cid or sid
                _cancel_active_task(history_key)
                await websocket.send_text(json.dumps({
                    "type": "cancel_ok",
                    "session_id": sid,
                }))
                request = json.loads(
                    await asyncio.wait_for(websocket.receive_text(), timeout=WS_TIMEOUT)
                )
                continue

            # ── Regular chat message ────────────────────────────────
            session_id = request.get("session_id", "default")
            request_id = request.get("request_id")
            user_message = request.get("user_message", "")
            conversation_id = request.get("conversation_id")
            audio_output = request.get("audio", False)  # client can request TTS

            if not user_message.strip():
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Empty user_message",
                }))
                request = json.loads(
                    await asyncio.wait_for(websocket.receive_text(), timeout=WS_TIMEOUT)
                )
                continue

            # Conversation-switch detection
            prev_cid = SESSION_CONVERSATION_MAP.get(session_id)
            if conversation_id and conversation_id != prev_cid:
                logger.info(
                    "Conversation switch: %s → %s", prev_cid, conversation_id
                )
                if prev_cid:
                    _cancel_active_task(prev_cid)

            history_key = conversation_id or session_id
            SESSION_CONVERSATION_MAP[session_id] = history_key

            # Initialise history if needed
            if history_key not in SESSIONS_HISTORY:
                SESSIONS_HISTORY[history_key] = []

            SESSIONS_HISTORY[history_key].append(
                {"role": "user", "content": user_message}
            )
            messages = SESSIONS_HISTORY[history_key]

            # Cancel any previous task for the same conversation
            _cancel_active_task(history_key)

            # Spawn generation task
            task = asyncio.create_task(
                handle_stream(
                    websocket=websocket,
                    session_id=session_id,
                    request_id=request_id,
                    messages=messages,
                    conversation_id=conversation_id,
                    qa_chain=qa_chain,
                    system_prompt=settings.SYSTEM_PROMPT,
                    model=settings.LLM_MODEL_ANSWER,
                    audio=audio_output,
                )
            )
            ACTIVE_TASKS[history_key] = task

            # Wait for next client message
            request = json.loads(
                await asyncio.wait_for(websocket.receive_text(), timeout=WS_TIMEOUT)
            )

        except asyncio.TimeoutError:
            logger.info("WebSocket idle timeout for session")
            break
        except WebSocketDisconnect:
            logger.info("Client disconnected")
            break
        except json.JSONDecodeError as exc:
            logger.warning("Invalid JSON from client: %s", exc)
            break
        except Exception as exc:
            logger.error("Unexpected error in WS loop: %s", exc, exc_info=True)
            break

    # ── Cleanup ─────────────────────────────────────────────────────
    if websocket.client_state.name != "DISCONNECTED":
        try:
            await websocket.close()
        except Exception:
            pass
