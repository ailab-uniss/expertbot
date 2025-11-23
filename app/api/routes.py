"""
ExpertBot — REST API routes.

Provides:
- ``POST /api/chat``           – synchronous RAG-based Q&A (streamed)
- ``GET  /api/conversations``  – list conversations
- ``GET  /api/conversations/{id}`` – get a single conversation
- ``POST /api/conversations``  – create (with optional auto-title)
- ``PUT  /api/conversations/{id}`` – update title / messages
- ``DELETE /api/conversations/{id}`` – soft-delete
- ``POST /api/conversations/{id}/messages`` – add message
- ``GET  /api/config/system-prompt`` – read system prompt
- ``PUT  /api/config/system-prompt`` – hot-swap the system prompt
- ``POST /api/index/rebuild``  – rebuild the FAISS index from docs
- ``GET  /api/health``         – health check
- ``GET  /api/admin/cache-stats`` – API-key cache statistics

All endpoints that mutate data are protected by API-key auth when
``API_KEYS`` is configured in settings.
"""

import datetime
import uuid
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.schemas import (
    ChatRequest,
    ConversationCreate,
    ConversationUpdate,
    ConversationResponse,
    MessageCreate,
    MessageResponse,
    SystemPromptUpdate,
    HealthResponse,
)
from app.models.models import Conversation, Message
from app.auth import require_api_key, get_cache_stats
from app.utils.title_generator import generate_conversation_title

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

# ── Dependencies (injected by main.py) ──────────────────────────────

_db_session_factory = None
_qa_chain = None
_settings = None
_vector_service = None


def inject_dependencies(session_factory, qa_chain, settings, vector_service):
    """Called once at startup to wire singletons into the router."""
    global _db_session_factory, _qa_chain, _settings, _vector_service
    _db_session_factory = session_factory
    _qa_chain = qa_chain
    _settings = settings
    _vector_service = vector_service


def _get_db():
    db = _db_session_factory()
    try:
        yield db
    finally:
        db.close()


# ── Chat ────────────────────────────────────────────────────────────

@router.post("/chat")
async def chat(
    body: ChatRequest,
    db: Session = Depends(_get_db),
    _auth=Depends(require_api_key),
):
    """
    Send a message and receive a streamed RAG answer.

    If ``conversation_id`` is provided the message is appended to the
    existing conversation; otherwise a new conversation is created.
    The response is streamed token-by-token via HTTP chunked transfer.
    """
    from app.ai.generate_answer import generate_answer

    # Resolve or create conversation
    if body.conversation_id:
        conversation = (
            db.query(Conversation)
            .filter(
                Conversation.id == body.conversation_id,
                Conversation.is_deleted == False,
            )
            .first()
        )
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
    else:
        conversation = Conversation(
            id=str(uuid.uuid4()),
            title=body.message[:60],
        )
        db.add(conversation)
        db.commit()
        db.refresh(conversation)

    # Persist user message
    user_msg = Message(
        id=str(uuid.uuid4()),
        conversation_id=conversation.id,
        role="user",
        content=body.message,
    )
    db.add(user_msg)
    conversation.updated_at = datetime.datetime.utcnow()
    db.commit()

    # Build message list from DB
    db_messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.asc())
        .all()
    )
    messages = [{"role": m.role, "content": m.content} for m in db_messages]

    # Stream the answer
    completion = generate_answer(
        messages=messages,
        qa_chain=_qa_chain,
        system_prompt=_settings.SYSTEM_PROMPT,
        model=_settings.LLM_MODEL_ANSWER,
    )

    collected: list[str] = []

    def _stream():
        for chunk in completion:
            if chunk.choices and chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                collected.append(text)
                yield text
        # After streaming — persist assistant message
        full_answer = "".join(collected)
        if full_answer:
            assistant_msg = Message(
                id=str(uuid.uuid4()),
                conversation_id=conversation.id,
                role="assistant",
                content=full_answer,
            )
            _db = _db_session_factory()
            try:
                _db.add(assistant_msg)
                _db.commit()
            finally:
                _db.close()

    return StreamingResponse(
        _stream(),
        media_type="text/plain",
        headers={"X-Conversation-Id": conversation.id},
    )


# ── Conversations CRUD ─────────────────────────────────────────────

@router.get("/conversations", response_model=list[ConversationResponse])
async def list_conversations(
    db: Session = Depends(_get_db),
    _auth=Depends(require_api_key),
):
    """Return all non-deleted conversations, newest first."""
    return (
        db.query(Conversation)
        .filter(Conversation.is_deleted == False)
        .order_by(Conversation.updated_at.desc())
        .all()
    )


@router.post("/conversations", response_model=ConversationResponse)
async def create_conversation(
    body: ConversationCreate,
    db: Session = Depends(_get_db),
    _auth=Depends(require_api_key),
):
    """
    Create a new conversation.

    If ``generate_title`` is ``true`` and messages are provided, an LLM
    call automatically generates a descriptive title.
    """
    if not _settings.ENABLE_CONVERSATION_STORAGE:
        raise HTTPException(status_code=403, detail="Conversation storage is disabled")

    # Auto-generate title if requested
    should_generate = (
        body.generate_title
        and body.messages
        and (not body.title or body.title.startswith("Conversation"))
    )
    if should_generate:
        msgs = [{"role": m.role, "content": m.content} for m in body.messages]
        generated = await generate_conversation_title(msgs)
        if generated:
            body.title = generated

    if not body.title:
        body.title = f"Conversation {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}"

    conversation_id = body.id or str(uuid.uuid4())
    conv = Conversation(id=conversation_id, title=body.title)
    db.add(conv)
    db.commit()
    db.refresh(conv)

    for msg in body.messages:
        db.add(Message(
            id=str(uuid.uuid4()),
            conversation_id=conv.id,
            role=msg.role,
            content=msg.content,
        ))
    db.commit()
    db.refresh(conv)
    return conv


@router.get("/conversations/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(
    conversation_id: str,
    db: Session = Depends(_get_db),
    _auth=Depends(require_api_key),
):
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.is_deleted == False,
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@router.put("/conversations/{conversation_id}", response_model=ConversationResponse)
async def update_conversation(
    conversation_id: str,
    body: ConversationUpdate,
    db: Session = Depends(_get_db),
    _auth=Depends(require_api_key),
):
    """Update title and/or replace the full message list."""
    if not _settings.ENABLE_CONVERSATION_STORAGE:
        raise HTTPException(status_code=403, detail="Conversation storage is disabled")

    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.is_deleted == False,
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    if body.title:
        conv.title = body.title

    if body.messages is not None:
        # Replace all messages
        db.query(Message).filter(Message.conversation_id == conversation_id).delete()
        for m in body.messages:
            db.add(Message(
                id=getattr(m, "id", None) or str(uuid.uuid4()),
                conversation_id=conversation_id,
                role=m.role,
                content=m.content,
            ))

    conv.updated_at = datetime.datetime.utcnow()
    db.commit()
    db.refresh(conv)
    return conv


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    db: Session = Depends(_get_db),
    _auth=Depends(require_api_key),
):
    """Soft-delete a conversation."""
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.is_deleted == False,
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    conv.is_deleted = True
    db.commit()
    return {"message": "Conversation deleted"}


@router.post("/conversations/{conversation_id}/messages", response_model=MessageResponse)
async def add_message(
    conversation_id: str,
    message: MessageCreate,
    db: Session = Depends(_get_db),
    _auth=Depends(require_api_key),
):
    """Append a single message to an existing conversation."""
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.is_deleted == False,
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")

    db_msg = Message(
        id=str(uuid.uuid4()),
        conversation_id=conversation_id,
        role=message.role,
        content=message.content,
    )
    db.add(db_msg)
    conv.updated_at = datetime.datetime.utcnow()
    db.commit()
    db.refresh(db_msg)
    return db_msg


# ── Configuration ───────────────────────────────────────────────────

@router.put("/config/system-prompt")
async def update_system_prompt(
    body: SystemPromptUpdate,
    _auth=Depends(require_api_key),
):
    """Hot-swap the system prompt without restarting the server."""
    _settings.SYSTEM_PROMPT = body.system_prompt
    logger.info("System prompt updated at runtime.")
    return {"message": "System prompt updated", "system_prompt": _settings.SYSTEM_PROMPT}


@router.get("/config/system-prompt")
async def get_system_prompt(_auth=Depends(require_api_key)):
    """Return the current system prompt."""
    return {"system_prompt": _settings.SYSTEM_PROMPT}


# ── Index management ───────────────────────────────────────────────

@router.post("/index/rebuild")
async def rebuild_index(_auth=Depends(require_api_key)):
    """Drop and rebuild the FAISS index from the documents directory."""
    global _qa_chain
    from app.ai.chain import ConversationalChain

    retriever = _vector_service.rebuild_index()
    _qa_chain = ConversationalChain(
        retriever=retriever,
        model_name=_settings.LLM_MODEL_RETRIEVER,
        temperature=_settings.LLM_TEMPERATURE,
        max_tokens=_settings.LLM_MAX_TOKENS,
    )
    return {"message": "FAISS index rebuilt successfully"}


# ── Admin / Monitoring ──────────────────────────────────────────────

@router.get("/admin/cache-stats")
async def cache_stats(_auth=Depends(require_api_key)):
    """Return API-key cache statistics."""
    return get_cache_stats()


# ── Health ──────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health():
    """Public health-check endpoint (no auth required)."""
    import os

    docs_exist = os.path.isdir(_settings.DOCS_DIRECTORY) and bool(
        os.listdir(_settings.DOCS_DIRECTORY)
    )
    return HealthResponse(
        status="ok",
        version="1.0.0",
        docs_loaded=docs_exist,
    )
