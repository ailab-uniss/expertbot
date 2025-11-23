"""
ExpertBot — Authentication middleware.

Provides two authentication strategies:

1. **API-key auth** — lightweight bearer-token scheme for machine-to-machine
   access.  Keys are validated against a configurable allow-list and cached
   with a configurable TTL.

2. **Firebase auth** — JWT verification via Firebase Admin SDK for
   mobile/web clients.  Tokens are cached identically.

Both strategies can be active simultaneously.  If neither ``API_KEYS``
nor ``FIREBASE_SERVICE_ACCOUNT_PATH`` is configured, the system runs in
**open-access mode** (suitable for local development).

Design rationale
----------------
The original production system used Firebase Admin SDK exclusively.
ExpertBot adds a self-contained API-key layer so that the platform
can be used without Firebase, while preserving the full Firebase
integration for client apps that need it.
"""

import hashlib
import logging
import time
from typing import Optional

from fastapi import Depends, HTTPException, Header, WebSocket

from app.config.settings import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory token cache  (mirrors the original Firebase token_cache pattern)
# ---------------------------------------------------------------------------
_cache: dict[str, dict] = {}
_CACHE_TTL = 3600  # seconds


def _hash(key: str) -> str:
    """SHA-256 hash of the full key (never truncate — same lesson learned
    as the original Firebase implementation)."""
    return hashlib.sha256(key.encode()).hexdigest()


def _valid_keys() -> set[str]:
    """Return the set of accepted API keys from settings."""
    settings = get_settings()
    raw = getattr(settings, "API_KEYS", "")
    if not raw:
        return set()
    return {k.strip() for k in raw.split(",") if k.strip()}


def verify_api_key(api_key: str) -> dict:
    """
    Validate an API key and return caller metadata.

    Returns
    -------
    dict
        ``{"key_hash": "…", "authenticated": True}``

    Raises
    ------
    ValueError
        If the key is missing or not in the allow-list.
    """
    if not api_key:
        raise ValueError("API key is required")

    h = _hash(api_key)

    # Cache hit
    if h in _cache and (time.time() - _cache[h]["ts"]) < _CACHE_TTL:
        logger.debug("API-key cache hit")
        return _cache[h]["info"]

    allowed = _valid_keys()
    # If no keys are configured → open access (development mode)
    if allowed and api_key not in allowed:
        raise ValueError("Invalid API key")

    info = {"key_hash": h, "authenticated": True}
    _cache[h] = {"info": info, "ts": time.time()}
    logger.info("API key verified and cached")
    return info


# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------

async def require_api_key(x_api_key: Optional[str] = Header(None)):
    """Dependency that enforces API-key auth on REST endpoints.

    If ``ENABLE_FIREBASE_AUTH`` is true, also accepts a Firebase ID token
    via the ``Authorization: Bearer <token>`` header.
    """
    settings = get_settings()

    # If no auth is configured at all → open mode
    has_api_keys = bool(getattr(settings, "API_KEYS", ""))
    has_firebase = bool(getattr(settings, "ENABLE_FIREBASE_AUTH", False))

    if not has_api_keys and not has_firebase:
        return {"authenticated": False, "mode": "open"}

    if x_api_key:
        try:
            return verify_api_key(x_api_key)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    raise HTTPException(status_code=401, detail="Missing X-Api-Key header")


async def require_firebase_or_api_key(
    x_api_key: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    """Dependency that accepts *either* API-key or Firebase Bearer token.

    Resolution order:
    1. ``X-Api-Key`` header → API-key validation
    2. ``Authorization: Bearer <token>`` → Firebase token verification
    3. Neither configured → open mode
    """
    settings = get_settings()
    has_api_keys = bool(getattr(settings, "API_KEYS", ""))
    has_firebase = bool(getattr(settings, "ENABLE_FIREBASE_AUTH", False))

    if not has_api_keys and not has_firebase:
        return {"authenticated": False, "mode": "open"}

    # Try API key first
    if x_api_key:
        try:
            return verify_api_key(x_api_key)
        except ValueError:
            pass  # fall through to Firebase

    # Try Firebase Bearer token
    if authorization and has_firebase:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            try:
                from app.auth.firebase import verify_firebase_token
                user_info = await verify_firebase_token(parts[1])
                return {"authenticated": True, "mode": "firebase", "user": user_info}
            except ValueError as exc:
                raise HTTPException(status_code=403, detail=str(exc))

    raise HTTPException(
        status_code=401,
        detail="Missing authentication — provide X-Api-Key or Authorization: Bearer <firebase_token>",
    )


async def ws_authenticate(websocket: WebSocket) -> dict:
    """
    Authenticate a WebSocket connection.

    Expects the **first message** to be a JSON object with one of::

        {"type": "auth", "api_key": "sk-…"}          # API-key auth
        {"type": "auth", "firebase_token": "eyJ…"}   # Firebase auth

    Returns caller info on success; closes the socket on failure.
    """
    import json

    settings = get_settings()
    has_api_keys = bool(getattr(settings, "API_KEYS", ""))
    has_firebase = bool(getattr(settings, "ENABLE_FIREBASE_AUTH", False))
    open_mode = not has_api_keys and not has_firebase

    try:
        raw = await websocket.receive_text()
        msg = json.loads(raw)
    except Exception as exc:
        await websocket.send_text(json.dumps({
            "type": "auth_fail",
            "reason": f"Error receiving auth message: {exc}",
        }))
        await websocket.close(code=1003)
        raise ValueError("Auth handshake failed")

    if msg.get("type") != "auth":
        await websocket.send_text(json.dumps({
            "type": "auth_fail",
            "reason": 'First message must be {"type": "auth", ...}',
        }))
        await websocket.close(code=1008)
        raise ValueError("Auth handshake failed")

    if open_mode:
        info = {"authenticated": False, "mode": "open"}
    else:
        info = None

        # Try API key
        api_key = msg.get("api_key", "")
        if api_key and has_api_keys:
            try:
                info = verify_api_key(api_key)
            except ValueError:
                pass

        # Try Firebase token
        firebase_token = msg.get("firebase_token", "") or msg.get("token", "")
        if info is None and firebase_token and has_firebase:
            try:
                from app.auth.firebase import verify_firebase_token
                user_info = await verify_firebase_token(firebase_token)
                info = {"authenticated": True, "mode": "firebase", "user": user_info}
            except ValueError:
                pass

        if info is None:
            await websocket.send_text(json.dumps({
                "type": "auth_fail",
                "reason": "Invalid credentials",
            }))
            await websocket.close(code=1008)
            raise ValueError("Auth handshake failed")

    await websocket.send_text(json.dumps({"type": "auth_ok"}))
    logger.info("WebSocket authenticated (mode=%s)", info.get("mode", "api_key"))
    return info


# ---------------------------------------------------------------------------
# Cache management (mirrors the original periodic cleaner)
# ---------------------------------------------------------------------------

def clean_cache():
    """Remove expired entries from the API-key cache."""
    now = time.time()
    expired = [h for h, v in _cache.items() if now - v["ts"] > _CACHE_TTL]
    for h in expired:
        _cache.pop(h, None)
    if expired:
        logger.info("Cleaned %d expired API-key cache entries", len(expired))


async def cache_cleaner_task():
    """Background task that periodically cleans the cache."""
    import asyncio
    while True:
        await asyncio.sleep(_CACHE_TTL / 2)
        clean_cache()


def get_cache_stats() -> dict:
    """Return cache statistics (for admin / monitoring endpoints)."""
    now = time.time()
    valid = sum(1 for v in _cache.values() if now - v["ts"] <= _CACHE_TTL)
    return {
        "total": len(_cache),
        "valid": valid,
        "expired": len(_cache) - valid,
        "ttl_seconds": _CACHE_TTL,
    }
