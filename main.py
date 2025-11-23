"""
ExpertBot — Application entry-point.

A lean FastAPI server that exposes a domain-agnostic RAG pipeline.
All domain specialisation happens through the SYSTEM_PROMPT and the
document corpus placed in DOCS_DIRECTORY.

Usage:
    uvicorn main:app --reload
"""

import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Load .env BEFORE any module reads env vars
load_dotenv()

from app.config.settings import get_settings
from app.db.database import setup_database, Base
from app.services.vector_store import VectorStoreService
from app.ai.chain import ConversationalChain
from app.api.routes import router as api_router, inject_dependencies
from app.websockets.endpoints import websocket_chat_endpoint
from app.websockets.handlers import cleanup_sessions
from app.auth import cache_cleaner_task
from app.auth.firebase import initialize_firebase, firebase_cache_cleaner_task

# ── Logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Settings ────────────────────────────────────────────────────────
settings = get_settings()

# ── Database ────────────────────────────────────────────────────────
engine, SessionLocal = setup_database()

# ── Vector store & chain ────────────────────────────────────────────
vector_service = VectorStoreService(
    docs_directory=settings.DOCS_DIRECTORY,
    index_path=settings.FAISS_INDEX_PATH,
    retriever_k=settings.RETRIEVER_K,
)
retriever = vector_service.get_retriever()

qa_chain = ConversationalChain(
    retriever=retriever,
    model_name=settings.LLM_MODEL_RETRIEVER,
    temperature=settings.LLM_TEMPERATURE,
    max_tokens=settings.LLM_MAX_TOKENS,
)

# ── FastAPI app ─────────────────────────────────────────────────────
app = FastAPI(
    title="ExpertBot API",
    description="Domain-agnostic RAG-based conversational API.",
    version="1.0.0",
)

# CORS
origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Wire dependencies into the router
inject_dependencies(SessionLocal, qa_chain, settings, vector_service)
app.include_router(api_router)


# ── WebSocket endpoint ──────────────────────────────────────────────
@app.websocket("/ws/chat")
async def ws_chat(websocket):
    """Full-duplex WebSocket endpoint for real-time streaming RAG chat."""
    await websocket_chat_endpoint(websocket, qa_chain, settings)


@app.on_event("startup")
async def startup():
    import asyncio

    logger.info("Creating database tables …")
    Base.metadata.create_all(bind=engine)

    # Initialise Firebase if enabled
    if settings.ENABLE_FIREBASE_AUTH:
        initialize_firebase()
        asyncio.create_task(firebase_cache_cleaner_task())

    # Background tasks — session cleanup & API-key cache cleaning
    asyncio.create_task(cleanup_sessions(max_idle_seconds=int(settings.WEBSOCKET_TIMEOUT)))
    asyncio.create_task(cache_cleaner_task())
    logger.info("ExpertBot ready  (REST + WebSocket).")


@app.get("/")
async def root():
    return {
        "service": "ExpertBot API",
        "version": "1.0.0",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
    )
