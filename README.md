# ExpertBot — Domain-Agnostic RAG Conversational API

---

## 1. Executive Summary

**ExpertBot** is a ready-to-deploy, domain-agnostic **Retrieval-Augmented Generation (RAG)** platform that transforms any document corpus into an intelligent conversational assistant.

Built on a battle-tested technology stack (FastAPI, LangChain, FAISS, OpenAI GPT‑4o), the system has been validated in a real-world production environment (cultural heritage tourism) and is now extracted, generalised, and hardened for horizontal reuse across **any knowledge domain**.

| Aspect | Detail |
|---|---|
| **Core capability** | Conversational Q&A grounded on a proprietary document base |
| **Domain flexibility** | Zero-code domain switch — change the documents and the system prompt |
| **Deployment** | Single-container Docker deploy; scales horizontally |
| **Maturity** | Validated in real-world production environment |

---

## 2. Production Validation

The RAG pipeline at the core of ExpertBot has been deployed and operated under real user load in a public-facing application, serving live users with streamed AI-generated answers grounded on a curated PDF corpus. The system has been tested with real documents, real user queries (including noisy speech-to-text input), and real infrastructure constraints (Ubuntu server, persistent WebSocket connections, concurrent sessions).

The domain-specific logic has since been factored out and replaced by a configurable **system prompt** and a pluggable **document directory**, making the platform reusable in any domain with zero code changes. Compared to the original deployment, ExpertBot:

- Removes all hardcoded API keys and secrets (now exclusively via environment variables)
- Preserves Firebase JWT authentication with token caching and adds a parallel API-key scheme
- Preserves full WebSocket real-time streaming with session management, concurrency control, and task cancellation
- Preserves text-to-speech audio streaming with dual provider support (OpenAI + Google Cloud) and streaming synthesis
- Preserves automatic LLM-generated conversation titles
- Generalises the system prompt, document pipeline, TTS voice/language for any domain

---

## 3. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        ExpertBot API                         │
│                                                              │
│  ┌────────────┐    ┌──────────────────┐    ┌──────────────┐  │
│  │   FastAPI   │───▶│ Conversational   │───▶│    OpenAI    │  │
│  │  REST API   │    │   RAG Chain      │    │   GPT‑4o    │  │
│  └─────┬──────┘    └───────┬──────────┘    └──────────────┘  │
│        │                   │                                  │
│  ┌─────▼──────┐    ┌───────▼──────────┐    ┌──────────────┐  │
│  │ WebSocket  │    │  FAISS Vector    │    │  TTS Engine  │  │
│  │  /ws/chat  │    │    Store         │    │ OpenAI/Google│  │
│  │ (streaming)│    │  (Embeddings)    │    │   (audio)    │  │
│  └─────┬──────┘    └───────┬──────────┘    └──────────────┘  │
│        │                   │                                  │
│  ┌─────▼──────┐    ┌───────▼──────────┐    ┌──────────────┐  │
│  │  Auth:     │    │  PDF Document   │    │  SQLite /    │  │
│  │ API-Key +  │    │    Corpus       │    │  PostgreSQL  │  │
│  │ Firebase   │    └─────────────────┘    └──────────────┘  │
│  └────────────┘                                              │
└──────────────────────────────────────────────────────────────┘
```

### Component breakdown

| Component | Technology | Role |
|---|---|---|
| **REST API** | FastAPI (Python) | Chat, conversation CRUD, configuration, admin, and health endpoints |
| **WebSocket** | FastAPI WebSocket + `asyncio` | Real-time streaming chat with auth handshake, session management, concurrency control and task cancellation |
| **API-Key Auth** | SHA-256 hashed keys, in-memory cache | Protects REST & WS endpoints; open-access mode available for development |
| **Firebase Auth** | Firebase Admin SDK | JWT token verification for mobile/web clients; token cache with configurable TTL |
| **RAG Chain** | LangChain + history-aware retriever | Reformulates follow-up questions, retrieves relevant chunks |
| **Vector Store** | FAISS (Facebook AI Similarity Search) | Stores document embeddings for fast semantic retrieval |
| **Embeddings** | OpenAI `text-embedding-ada-002` | Converts text chunks into dense vectors |
| **Answer Generation** | OpenAI GPT-4o (streamed) | Produces the final natural-language answer |
| **Text-to-Speech** | OpenAI TTS / Google Cloud TTS (Chirp3-HD) | Dual-provider audio synthesis with batch and streaming modes |
| **Title Generator** | OpenAI GPT-4o (async) | Automatic LLM-generated conversation titles |
| **Persistence** | SQLAlchemy (SQLite / PostgreSQL) | Stores conversation history with soft-delete |
| **Configuration** | Pydantic Settings + `.env` | All parameters configurable without code changes |

---

## 4. Core Features

### 4.1 Domain-Agnostic RAG Pipeline
- Ingest **any PDF document corpus** — technical manuals, legal texts, scientific papers, product catalogs
- Automatic chunking, embedding, and FAISS indexing
- History-aware retrieval: follow-up questions are automatically reformulated for better search results

### 4.2 Configurable System Prompt
- The assistant's persona, tone, language, and domain constraints are controlled by a single **system prompt** parameter
- The system prompt can be changed at runtime via API without restart (`PUT /api/config/system-prompt`)
- Examples:
  - *Legal advisor*: "You are a legal assistant specialised in Italian contract law…"
  - *Medical triage*: "You are a medical information assistant. Never provide diagnoses…"
  - *Technical support*: "You are a support engineer for product X…"

### 4.3 Dual Streaming Interface (REST + WebSocket)
- **HTTP streaming** — `POST /api/chat` delivers answers token-by-token via HTTP chunked transfer
- **WebSocket streaming** — `WS /ws/chat` provides a full-duplex persistent connection for real-time conversational interaction
  - Auth handshake protocol
  - Conversation history loading/switching
  - Active task cancellation (user can abort a running generation)
  - Session-based concurrency management with per-conversation isolation

### 4.4 Dual Authentication (API-Key + Firebase)
- **API-Key auth** — Bearer API-key authentication on all mutating endpoints
  - SHA-256 hashed key validation with in-memory cache and configurable TTL
  - **Open-access mode** when no keys are configured (for development)
  - WebSocket auth handshake — first message must be `{"type": "auth", "api_key": "…"}`
- **Firebase auth** — Full Firebase Admin SDK integration for mobile/web clients
  - JWT token verification with configurable clock-skew tolerance
  - Token cache with TTL to minimise Firebase verification calls
  - Service-account JSON or Application Default Credentials
  - WebSocket auth handshake also accepts `{"type": "auth", "firebase_token": "…"}`
- Both strategies can coexist — the system tries API-key first, then Firebase
- Designed as a swap point for OAuth2/OIDC integration

### 4.5 Conversation Management
- Full CRUD API for conversations with soft-delete
- **Automatic LLM-generated titles** — when creating a conversation, the LLM can generate a descriptive title from the content
- Message append and full-message-list replacement
- Conversation history persisted in SQL database (SQLite default, PostgreSQL supported)

### 4.6 Text-to-Speech Audio Streaming
- **Dual TTS provider** — choose between OpenAI TTS (`gpt-4o-mini-tts`) and Google Cloud TTS (Chirp3-HD)
- **Sentence-level audio streaming** — text is accumulated until a sentence boundary, then converted to PCM audio and streamed as base64-encoded `audio_chunk` messages via WebSocket
- **Google Streaming Synthesis** — optional ultra-low-latency mode using Google's `StreamingSynthesize` API for sub-second time-to-first-audio
- **Intelligent buffering** — `StreamingTTSBuffer` accumulates text and flushes at sentence boundaries or character thresholds
- **Markdown stripping** — all formatting is removed before TTS to prevent the engine from reading `*`, `#`, etc.
- Configurable voice, language, and provider via environment variables
- Client requests audio by adding `"audio": true` to WebSocket chat messages

### 4.7 Session & Concurrency Management
- In-memory session history with per-conversation isolation (`SESSIONS_HISTORY`)
- Active task tracking (`ACTIVE_TASKS`) — ensures only one generation runs per conversation
- Conversation-switch detection — automatically cancels the previous generation when switching context
- Background cleanup task to prevent unbounded memory growth from stale sessions

### 4.8 Live Index Rebuild
- `POST /api/index/rebuild` — add or replace documents and rebuild the vector index without downtime

### 4.9 Production-Ready Deployment
- **Docker** container with single-command deploy
- Configurable via environment variables (12-factor app)
- Health-check endpoint (`GET /api/health`)
- Admin/monitoring endpoint (`GET /api/admin/cache-stats`)
- OpenAPI / Swagger documentation auto-generated at `/docs`

---

## 5. API Reference

### REST Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|:----:|-------------|
| `POST` | `/api/chat` | 🔑 | Send a message, receive a streamed RAG answer |
| `GET` | `/api/conversations` | 🔑 | List all conversations |
| `GET` | `/api/conversations/{id}` | 🔑 | Get a conversation with messages |
| `POST` | `/api/conversations` | 🔑 | Create a conversation (with auto-title) |
| `PUT` | `/api/conversations/{id}` | 🔑 | Update title / replace messages |
| `DELETE` | `/api/conversations/{id}` | 🔑 | Soft-delete a conversation |
| `POST` | `/api/conversations/{id}/messages` | 🔑 | Append a message |
| `GET` | `/api/config/system-prompt` | 🔑 | Get current system prompt |
| `PUT` | `/api/config/system-prompt` | 🔑 | Update system prompt at runtime |
| `POST` | `/api/index/rebuild` | 🔑 | Rebuild the FAISS index from documents |
| `GET` | `/api/admin/cache-stats` | 🔑 | API-key cache statistics |
| `GET` | `/api/health` | — | Service health check |

### WebSocket Endpoint

| Protocol | Endpoint | Description |
|----------|----------|-------------|
| `WS` | `/ws/chat` | Full-duplex streaming RAG chat |

#### WebSocket Protocol

1. **Connect** — `ws://host:port/ws/chat`
2. **Authenticate** — send one of:
   - `{"type": "auth", "api_key": "sk-…"}` (API-key)
   - `{"type": "auth", "firebase_token": "eyJ…"}` (Firebase JWT)
   - Server responds `{"type": "auth_ok"}`
3. **Load history** *(optional)* — `{"type": "load_history", "conversation_id": "…", "history": [...]}`
4. **Send message** — `{"type": "message", "session_id": "…", "user_message": "…", "conversation_id": "…", "audio": true}`
5. **Receive text chunks** — `{"type": "chunk", "content": "token", …}` streamed token-by-token
6. **Receive audio chunks** *(if audio=true)* — `{"type": "audio_chunk", "audio_data": "<base64 PCM>", …}`
7. **End of answer** — `{"type": "end", …}`
8. **Cancel** — `{"type": "control", "command": "CANCEL", "session_id": "…"}` → `{"type": "cancel_ok"}`
9. **Delete history** — `{"type": "delete_history", "conversation_id": "…"}` → `{"type": "history_deleted"}`

### Example: Chat request

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -H "X-Api-Key: your-api-key" \
  -d '{"message": "What are the main requirements in section 3?"}'
```

### Example: Update system prompt

```bash
curl -X PUT http://localhost:8000/api/config/system-prompt \
  -H "Content-Type: application/json" \
  -H "X-Api-Key: your-api-key" \
  -d '{"system_prompt": "You are an expert in renewable energy policy. Answer questions based on the provided regulatory documents."}'
```

### Example: WebSocket session (Python)

```python
import asyncio, json, websockets

async def chat():
    async with websockets.connect("ws://localhost:8000/ws/chat") as ws:
        # Authenticate
        await ws.send(json.dumps({"type": "auth", "api_key": "your-key"}))
        print(json.loads(await ws.recv()))  # {"type": "auth_ok"}

        # Send message
        await ws.send(json.dumps({
            "type": "message",
            "session_id": "s1",
            "user_message": "Summarise the key findings.",
        }))

        # Receive streamed answer
        while True:
            data = json.loads(await ws.recv())
            if data["type"] == "chunk":
                print(data["content"], end="", flush=True)
            elif data["type"] == "end":
                break

asyncio.run(chat())
```

---

## 6. Quick Start

### Prerequisites
- Python 3.11+
- An OpenAI API key

### Installation

```bash
# Clone the repository
cd EXPERTBOT

# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env and set OPENAI_API_KEY

# Add your documents
mkdir -p docs
cp /path/to/your/documents/*.pdf docs/

# Start the server
uvicorn main:app --reload
```

The API is now available at `http://localhost:8000`. Interactive documentation at `http://localhost:8000/docs`.

### Docker

```bash
docker build -t expertbot .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=sk-... \
  -v ./docs:/app/docs \
  expertbot
```

---

## 7. Configuration

All configuration is managed through environment variables (or a `.env` file):

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key |
| `LLM_MODEL_ANSWER` | `gpt-4o` | Model for answer generation |
| `LLM_MODEL_RETRIEVER` | `gpt-3.5-turbo` | Model for query reformulation |
| `LLM_TEMPERATURE` | `0.2` | Generation temperature |
| `LLM_MAX_TOKENS` | `1024` | Max tokens per response |
| `DOCS_DIRECTORY` | `docs` | Path to PDF document corpus |
| `FAISS_INDEX_PATH` | `faiss_index` | FAISS index persistence path |
| `RETRIEVER_K` | `4` | Number of chunks retrieved per query |
| `SYSTEM_PROMPT` | *(generic assistant)* | System prompt defining the assistant persona |
| `API_KEYS` | *(empty — open access)* | Comma-separated API keys for authentication |
| `ENABLE_FIREBASE_AUTH` | `false` | Enable Firebase JWT authentication |
| `FIREBASE_SERVICE_ACCOUNT_PATH` | *(empty)* | Path to Firebase service-account JSON |
| `FIREBASE_TOKEN_CACHE_TTL` | `3600` | TTL for verified Firebase token cache |
| `FIREBASE_CLOCK_SKEW_TOLERANCE` | `60` | Allowed clock-skew for token verification |
| `TTS_PROVIDER` | `openai` | TTS provider: `openai` or `google` |
| `TTS_VOICE` | `alloy` | Voice identifier (provider-specific) |
| `TTS_LANGUAGE_CODE` | `en-US` | BCP-47 language code (Google TTS) |
| `ENABLE_STREAMING_TTS` | `false` | Use Google Streaming Synthesis |
| `DATABASE_URL` | `sqlite:///expertbot.db` | SQLAlchemy connection string |
| `ENABLE_CONVERSATION_STORAGE` | `true` | Enable/disable conversation persistence |
| `WEBSOCKET_TIMEOUT` | `300` | WebSocket idle timeout (seconds) |
| `CORS_ORIGINS` | `*` | Comma-separated CORS origins |
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |

---

## 8. Project Structure

```
EXPERTBOT/
├── main.py                     # Application entry-point (REST + WebSocket)
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container build
├── .env.example                # Configuration template
├── .gitignore
├── docs/                       # ← Place your PDF documents here
├── faiss_index/                # Auto-generated vector index
└── app/
    ├── ai/
    │   ├── chain.py            # History-aware conversational retrieval chain
    │   └── generate_answer.py  # Answer generation with streaming
    ├── api/
    │   ├── routes.py           # FastAPI REST endpoints (chat, CRUD, admin)
    │   └── schemas.py          # Pydantic request/response models
    ├── auth/
    │   ├── __init__.py         # Dual auth: API-key + Firebase, WS handshake
    │   └── firebase.py         # Firebase Admin SDK token verification & cache
    ├── config/
    │   └── settings.py         # Centralised configuration (Pydantic Settings)
    ├── db/
    │   └── database.py         # SQLAlchemy engine & session setup
    ├── models/
    │   └── models.py           # ORM models (Conversation, Message)
    ├── services/
    │   └── vector_store.py     # FAISS vector store management
    ├── utils/
    │   ├── __init__.py         # Convenience re-exports
    │   ├── title_generator.py  # LLM-based conversation title generation
    │   └── tts.py              # TTS: OpenAI + Google Cloud (batch & streaming)
    └── websockets/
        ├── endpoints.py        # WebSocket /ws/chat full protocol
        └── handlers.py         # Streaming generation + TTS audio, sessions
```

---

## 9. Security Considerations

- **No hardcoded secrets.** All API keys and credentials are loaded exclusively from environment variables.
- **Dual authentication.** REST endpoints accept `X-Api-Key` header **or** Firebase `Authorization: Bearer` token.  WebSocket uses a typed auth handshake supporting both.
- **API-key validation.** Keys are SHA-256 hashed and cached with configurable TTL.
- **Firebase token verification.** JWT tokens are verified via Firebase Admin SDK with clock-skew tolerance; results are cached.
- **Open-access mode.** When neither `API_KEYS` nor `ENABLE_FIREBASE_AUTH` is configured, all endpoints are accessible without auth — ideal for local development.
- **No credential files** are included in the repository.
- **CORS** is configurable and defaults to restrictive in production.
- **Input validation** is enforced via Pydantic schemas on all endpoints.
- The system is designed to be deployed behind a reverse proxy (nginx, Traefik) with TLS termination.

---

## 10. Roadmap

| Phase | Activities |
|-------|------------|
| **Current** | Core RAG pipeline with WebSocket streaming, dual auth (API-key + Firebase), TTS audio streaming, session management — validated in production |
| **Next** | OAuth2/OIDC authentication; rate limiting; automated test suite; CI/CD pipeline |
| | Horizontal scaling (Kubernetes); vector-store alternatives (Qdrant, Pinecone); multi-modal document ingestion (DOCX, HTML, Markdown) |
| | Production monitoring (OpenTelemetry, Prometheus); SLA-backed deployment; enterprise SSO integration |
| | Full commercial product; managed SaaS offering; white-label platform |

---

## 11. Technology Stack

| Layer | Technology | License |
|---|---|---|
| Language | Python 3.11+ | PSF |
| Web Framework | FastAPI | MIT |
| LLM Orchestration | LangChain | MIT |
| Vector Database | FAISS (Meta) | MIT |
| LLM Provider | OpenAI GPT-4o | Commercial API |
| Embeddings | OpenAI text-embedding-ada-002 | Commercial API |
| Text-to-Speech | OpenAI TTS / Google Cloud TTS | Commercial API |
| Authentication | Firebase Admin SDK + API-Key | Apache 2.0 / Custom |
| ORM | SQLAlchemy | MIT |
| Containerisation | Docker | Apache 2.0 |

---

*ExpertBot — University of Sassari, Dipartimento di Ingegneria*
