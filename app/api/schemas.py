"""
ExpertBot — Pydantic schemas for REST API request/response models.
"""

import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


# ── Messages ────────────────────────────────────────────────────────


class MessageCreate(BaseModel):
    role: str
    content: str


class MessageResponse(BaseModel):
    id: str
    role: str
    content: str
    created_at: datetime.datetime

    class Config:
        from_attributes = True


# ── Conversations ───────────────────────────────────────────────────


class ConversationCreate(BaseModel):
    id: Optional[str] = Field(
        default=None,
        description="Client-generated UUID. Server generates one if omitted.",
    )
    title: Optional[str] = None
    messages: List[MessageCreate] = []
    generate_title: bool = Field(
        default=True,
        description=(
            "When true, the LLM generates a descriptive title from the "
            "conversation content (overrides a blank/generic title)."
        ),
    )


class ConversationResponse(BaseModel):
    id: str
    title: str
    created_at: datetime.datetime
    updated_at: datetime.datetime
    messages: List[MessageResponse] = []

    class Config:
        from_attributes = True


class ConversationUpdate(BaseModel):
    """Body for ``PUT /api/conversations/{id}``."""

    title: Optional[str] = None
    messages: Optional[List[MessageCreate]] = Field(
        default=None,
        description=(
            "If provided, the full message list replaces the existing one. "
            "Omit to leave messages unchanged."
        ),
    )


# ── Chat (simple request/response) ─────────────────────────────────


class ChatRequest(BaseModel):
    """Body for the ``POST /api/chat`` endpoint."""

    conversation_id: Optional[str] = Field(
        default=None,
        description="Existing conversation to continue. Omit to start a new one.",
    )
    message: str = Field(..., min_length=1, description="User message.")


class ChatResponse(BaseModel):
    """Response for the ``POST /api/chat`` endpoint."""

    conversation_id: str
    answer: str


# ── System prompt override ──────────────────────────────────────────


class SystemPromptUpdate(BaseModel):
    """Body for ``PUT /api/config/system-prompt``."""

    system_prompt: str = Field(
        ..., min_length=1, description="New system prompt."
    )


# ── Health ──────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    status: str
    version: str
    docs_loaded: bool
