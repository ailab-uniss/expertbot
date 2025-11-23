"""
ExpertBot — Application settings.

All secrets are loaded exclusively from environment variables.
No API key is ever hardcoded in the source code.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """Central configuration loaded from environment / .env file."""

    # ── LLM Provider ────────────────────────────────────────────────
    OPENAI_API_KEY: str = Field(
        ...,
        description="OpenAI API key – REQUIRED. Loaded from env var OPENAI_API_KEY.",
    )
    LLM_MODEL_ANSWER: str = Field(
        default="gpt-4o",
        description="Model used to generate the final answer.",
    )
    LLM_MODEL_RETRIEVER: str = Field(
        default="gpt-3.5-turbo",
        description="Model used to reformulate user queries for retrieval.",
    )
    LLM_TEMPERATURE: float = Field(default=0.2, ge=0, le=2)
    LLM_MAX_TOKENS: int = Field(default=1024, ge=1)

    # ── RAG / Vector Store ──────────────────────────────────────────
    DOCS_DIRECTORY: str = Field(
        default="docs",
        description="Path to the directory containing the document corpus (PDF).",
    )
    FAISS_INDEX_PATH: str = Field(
        default="faiss_index",
        description="Path where the FAISS index is persisted on disk.",
    )
    RETRIEVER_K: int = Field(
        default=4,
        description="Number of documents returned by the retriever.",
    )

    # ── System Prompt ───────────────────────────────────────────────
    SYSTEM_PROMPT: str = Field(
        default=(
            "You are a helpful, knowledgeable expert assistant. "
            "Answer the user's questions accurately using the context provided. "
            "If the context does not contain enough information, say so honestly. "
            "Always answer in the same language the user is using."
        ),
        description=(
            "The system prompt that shapes the assistant persona. "
            "Override this to specialise the bot on any domain."
        ),
    )

    # ── Authentication ──────────────────────────────────────────────
    API_KEYS: str = Field(
        default="",
        description=(
            "Comma-separated list of valid API keys.  "
            "Leave empty for open access (development mode)."
        ),
    )
    ENABLE_FIREBASE_AUTH: bool = Field(
        default=False,
        description="Enable Firebase Admin SDK for JWT token verification.",
    )
    FIREBASE_SERVICE_ACCOUNT_PATH: str = Field(
        default="",
        description=(
            "Path to Firebase service-account JSON.  "
            "If empty, uses Application Default Credentials."
        ),
    )
    FIREBASE_TOKEN_CACHE_TTL: int = Field(
        default=3600,
        description="TTL (seconds) for verified Firebase token cache entries.",
    )
    FIREBASE_CLOCK_SKEW_TOLERANCE: int = Field(
        default=60,
        description="Allowed clock-skew (seconds) when verifying Firebase tokens.",
    )

    # ── Text-to-Speech ──────────────────────────────────────────────
    TTS_PROVIDER: str = Field(
        default="openai",
        description='TTS provider: "openai" or "google".',
    )
    TTS_VOICE: str = Field(
        default="alloy",
        description="Voice identifier (provider-specific).",
    )
    TTS_LANGUAGE_CODE: str = Field(
        default="en-US",
        description="BCP-47 language code for Google Cloud TTS.",
    )
    ENABLE_STREAMING_TTS: bool = Field(
        default=False,
        description="Use Google Streaming Synthesis for lower latency audio.",
    )

    # ── Server ──────────────────────────────────────────────────────
    HOST: str = Field(default="0.0.0.0")
    PORT: int = Field(default=8000)
    CORS_ORIGINS: str = Field(
        default="*",
        description="Comma-separated list of allowed CORS origins.",
    )
    WEBSOCKET_TIMEOUT: float = Field(
        default=300.0,
        description="WebSocket idle timeout in seconds.",
    )

    # ── Database ────────────────────────────────────────────────────
    DATABASE_URL: str = Field(
        default="sqlite:///expertbot.db",
        description="SQLAlchemy database URL.",
    )
    ENABLE_CONVERSATION_STORAGE: bool = Field(
        default=True,
        description="Enable/disable conversation persistence in the database.",
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
