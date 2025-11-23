"""
ExpertBot — Firebase Authentication module.

Provides Firebase Admin SDK integration for JWT token verification,
with an in-memory token cache to minimize verification overhead on
hot paths (WebSocket handshake, REST endpoints).

Design notes
------------
Ported from the production system where Firebase authenticates
mobile/web clients.  The module:
- Initialises Firebase Admin SDK from a service-account JSON or
  Application Default Credentials
- Verifies ID tokens with configurable clock-skew tolerance
- Caches verified tokens (SHA-256 hashed) with a configurable TTL
- Runs a background task that periodically evicts expired entries

All secrets are loaded from environment variables or external files —
no credentials are ever hardcoded.
"""

import asyncio
import hashlib
import logging
import os
import time
from typing import Any, Dict, Optional

import firebase_admin
from firebase_admin import auth, credentials

from app.config.settings import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token cache  (key = sha256(token), value = {user_info, timestamp})
# ---------------------------------------------------------------------------
_token_cache: Dict[str, Dict[str, Any]] = {}


def _hash_token(token: str) -> str:
    """SHA-256 hash of the *full* token.

    CRITICAL: never truncate — the first N chars of JWTs from different
    users are identical (header), so truncating causes collisions.
    """
    return hashlib.sha256(token.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Firebase initialisation
# ---------------------------------------------------------------------------

def initialize_firebase() -> None:
    """Initialise Firebase Admin SDK.

    Credential resolution order:
    1. ``FIREBASE_SERVICE_ACCOUNT_PATH`` env var → service-account JSON
    2. ``GOOGLE_APPLICATION_CREDENTIALS`` env var (Application Default Credentials)
    3. Default ADC (e.g. on GCP)
    """
    if firebase_admin._apps:
        logger.info("Firebase Admin SDK already initialised")
        return

    settings = get_settings()
    sa_path = getattr(settings, "FIREBASE_SERVICE_ACCOUNT_PATH", "")

    try:
        if sa_path and os.path.isfile(sa_path):
            logger.info("Initialising Firebase with service-account file: %s", sa_path)
            cred = credentials.Certificate(sa_path)
            firebase_admin.initialize_app(cred)
        else:
            logger.info("Initialising Firebase with Application Default Credentials")
            firebase_admin.initialize_app()

        logger.info("Firebase Admin SDK initialised successfully")
    except Exception as exc:
        logger.error("Failed to initialise Firebase Admin SDK: %s", exc)
        logger.warning(
            "Firebase authentication is DISABLED — "
            "running in anonymous / API-key-only mode."
        )


# ---------------------------------------------------------------------------
# Token verification
# ---------------------------------------------------------------------------

async def verify_firebase_token(token: str) -> Dict[str, Any]:
    """Verify a Firebase ID token (JWT) and return the decoded claims.

    Parameters
    ----------
    token : str
        The raw Firebase ID token from the client.

    Returns
    -------
    dict
        Decoded token claims (``uid``, ``email``, ``name``, …).

    Raises
    ------
    ValueError
        If the token is missing, invalid, expired, or revoked.
    """
    if not token:
        raise ValueError("Token is required")

    settings = get_settings()
    cache_ttl = getattr(settings, "FIREBASE_TOKEN_CACHE_TTL", 3600)
    clock_skew = getattr(settings, "FIREBASE_CLOCK_SKEW_TOLERANCE", 60)

    token_hash = _hash_token(token)

    # ── Cache hit ───────────────────────────────────────────────────
    cached = _token_cache.get(token_hash)
    if cached and (time.time() - cached["ts"]) < cache_ttl:
        logger.debug("Firebase token cache hit for uid=%s", cached["info"].get("uid"))
        return cached["info"]

    # ── Verify against Firebase ─────────────────────────────────────
    if not firebase_admin._apps:
        initialize_firebase()

    try:
        user_info: Dict[str, Any] = await asyncio.to_thread(
            lambda: auth.verify_id_token(token, clock_skew_seconds=clock_skew)
        )
    except auth.InvalidIdTokenError as exc:
        raise ValueError(f"Invalid Firebase token: {exc}") from exc
    except auth.ExpiredIdTokenError as exc:
        raise ValueError("Firebase token expired") from exc
    except auth.RevokedIdTokenError as exc:
        raise ValueError("Firebase token revoked") from exc
    except auth.CertificateFetchError as exc:
        raise ValueError("Error fetching Firebase certificates") from exc
    except Exception as exc:
        raise ValueError(f"Firebase token verification failed: {exc}") from exc

    # ── Cache the result ────────────────────────────────────────────
    _token_cache[token_hash] = {"info": user_info, "ts": time.time()}
    logger.info("Firebase token verified and cached for uid=%s", user_info.get("uid"))
    return user_info


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------

def clean_token_cache() -> int:
    """Remove expired entries from the token cache.  Returns count removed."""
    settings = get_settings()
    ttl = getattr(settings, "FIREBASE_TOKEN_CACHE_TTL", 3600)
    now = time.time()
    expired = [h for h, v in _token_cache.items() if now - v["ts"] > ttl]
    for h in expired:
        _token_cache.pop(h, None)
    if expired:
        logger.info("Cleaned %d expired Firebase token(s) from cache", len(expired))
    return len(expired)


async def firebase_cache_cleaner_task() -> None:
    """Background coroutine that periodically evicts stale tokens."""
    settings = get_settings()
    ttl = getattr(settings, "FIREBASE_TOKEN_CACHE_TTL", 3600)
    while True:
        await asyncio.sleep(ttl / 2)
        clean_token_cache()


def get_firebase_cache_stats() -> dict:
    """Return cache statistics for monitoring / admin endpoints."""
    settings = get_settings()
    ttl = getattr(settings, "FIREBASE_TOKEN_CACHE_TTL", 3600)
    now = time.time()
    valid = sum(1 for v in _token_cache.values() if now - v["ts"] <= ttl)
    return {
        "total": len(_token_cache),
        "valid": valid,
        "expired": len(_token_cache) - valid,
        "ttl_seconds": ttl,
    }
