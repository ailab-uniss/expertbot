"""
ExpertBot — Text-to-Speech module.

Provides a pluggable TTS layer with two providers:
- **OpenAI** (``gpt-4o-mini-tts``) — low-latency, streaming-capable
- **Google Cloud** (Chirp3-HD) — high-quality, supports SSML and
  streaming synthesis via ``StreamingSynthesize``

Provider selection is controlled by the ``TTS_PROVIDER`` setting
(``"openai"`` | ``"google"``).  Both providers emit raw **PCM
LINEAR16 audio at 24 kHz**, so the consumer (WebSocket handler) can
treat them identically.

Design notes
------------
Ported from the production system (711 lines).  Domain-specific
pronunciation overrides have been removed; users can add their own
via ``CUSTOM_PRONUNCIATIONS`` or SSML markup.  The streaming TTS
buffer (``StreamingTTSBuffer``) and the Google Streaming Synthesis
pipeline are preserved in full.
"""

import asyncio
import logging
import os
import re
from typing import AsyncIterator, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

# Detect sentence-ending punctuation (ignores decimals like "3.14")
sentence_end_pattern = re.compile(r"(?<!\d)[.!?]\s*$")

# Threshold (chars) before forcing a split at a comma
LONG_PHRASE_THRESHOLD = 250


# ---------------------------------------------------------------------------
# Text filters (prepare text for TTS)
# ---------------------------------------------------------------------------

def remove_markdown(text: str) -> str:
    """Strip Markdown formatting so that TTS engines don't read ``*``, ``#``, etc."""
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = re.sub(r"~~([^~]+)~~", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)       # links
    text = re.sub(r"!\[([^\]]*)\]\([^\)]+\)", r"\1", text)      # images
    text = re.sub(r"^>\s+", "", text, flags=re.MULTILINE)       # blockquote
    text = re.sub(r"^[\*\-\+]\s+", "", text, flags=re.MULTILINE)  # ul
    text = re.sub(r"^\d+\.\s+", "", text, flags=re.MULTILINE)   # ol
    text = re.sub(r"^[\-\*_]{3,}\s*$", "", text, flags=re.MULTILINE)  # hr
    text = re.sub(r"```[^`]*```", "", text, flags=re.DOTALL)    # code blocks
    text = re.sub(r"<[^>]+>", "", text)                          # HTML tags
    text = re.sub(r"\s+", " ", text).strip()
    return text


def filter_tts_text(text: str) -> str:
    """Apply all pre-processing filters before sending text to TTS."""
    return remove_markdown(text)


# ---------------------------------------------------------------------------
# Provider: OpenAI TTS
# ---------------------------------------------------------------------------

async def convert_text_to_speech_openai(
    text: str,
    context: Optional[str] = None,
    voice: str = "alloy",
    instructions: Optional[str] = None,
) -> bytes:
    """Convert *text* to PCM audio via the OpenAI TTS API.

    Returns raw PCM bytes (LINEAR16 @ 24 kHz).
    """
    from openai import AsyncOpenAI

    filtered = filter_tts_text(text)
    if not filtered or len(filtered.strip()) < 2:
        raise ValueError("Text too short for TTS conversion")

    client = AsyncOpenAI()  # uses OPENAI_API_KEY env var
    tts_instructions = instructions or "Speak clearly and at a natural pace."

    logger.info("OpenAI TTS — text: '%s' (%d chars)", filtered[:60], len(filtered))

    async with client.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice=voice,
        input=filtered,
        speed=1.0,
        instructions=tts_instructions,
        response_format="pcm",
    ) as response:
        if response.status_code != 200:
            raise ValueError(f"OpenAI TTS HTTP error: {response.status_code}")
        audio_data = await response.read()

    if not audio_data:
        raise ValueError("OpenAI TTS returned empty audio")

    logger.info("OpenAI TTS — %d bytes", len(audio_data))
    return audio_data


# ---------------------------------------------------------------------------
# Provider: Google Cloud TTS
# ---------------------------------------------------------------------------

async def convert_text_to_speech_google(
    text: str,
    context: Optional[str] = None,
    voice_name: str = "en-US-Chirp3-HD-Charon",
    language_code: str = "en-US",
) -> bytes:
    """Convert *text* to PCM audio via Google Cloud TTS (Chirp3 HD).

    Requires ``google-cloud-texttospeech`` and valid credentials
    (``GOOGLE_APPLICATION_CREDENTIALS`` env var).

    Returns raw PCM bytes (LINEAR16 @ 24 kHz).
    """
    from google.cloud import texttospeech_v1beta1 as texttospeech

    filtered = filter_tts_text(text)
    if not filtered or len(filtered.strip()) < 2:
        raise ValueError("Text too short for TTS conversion")

    logger.info("Google TTS — text: '%s' (%d chars)", filtered[:60], len(filtered))

    def _synthesize():
        client = texttospeech.TextToSpeechClient()
        voice = texttospeech.VoiceSelectionParams(
            name=voice_name,
            language_code=language_code,
        )
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            sample_rate_hertz=24000,
        )
        synthesis_input = texttospeech.SynthesisInput(text=filtered)
        response = client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config,
        )
        return response.audio_content

    audio_content = await asyncio.to_thread(_synthesize)

    if not audio_content:
        raise ValueError("Google TTS returned empty audio")

    logger.info("Google TTS — %d bytes", len(audio_content))
    return audio_content


# ---------------------------------------------------------------------------
# Universal wrapper
# ---------------------------------------------------------------------------

async def convert_text_to_speech(
    text: str,
    context: Optional[str] = None,
    provider: Optional[str] = None,
    **kwargs,
) -> bytes:
    """Universal TTS wrapper — dispatches to the configured provider.

    Parameters
    ----------
    text : str
        The text to synthesise.
    context : str, optional
        Context hint for the TTS engine.
    provider : str, optional
        ``"openai"`` or ``"google"``.  Falls back to ``TTS_PROVIDER``
        env var, then to ``"openai"``.
    **kwargs
        Forwarded to the provider-specific function (voice, language, …).

    Returns
    -------
    bytes
        Raw PCM audio (LINEAR16, 24 kHz).
    """
    if provider is None:
        provider = os.environ.get("TTS_PROVIDER", "openai").lower()
    else:
        provider = provider.lower()

    if provider not in ("openai", "google"):
        raise ValueError(f"Unknown TTS provider: '{provider}'. Use 'openai' or 'google'.")

    if provider == "google":
        return await convert_text_to_speech_google(text, context, **kwargs)
    return await convert_text_to_speech_openai(text, context, **kwargs)


# ============================================================================
# Streaming TTS
# ============================================================================

class StreamingTTSBuffer:
    """Intelligent buffer for streaming TTS.

    Accumulates text and flushes it to the TTS engine when a sentence
    boundary is detected or when the buffer exceeds *min_chars*.
    """

    def __init__(self, min_chars: int = 15):
        self.buffer = ""
        self.min_chars = min_chars
        self.queue: Optional[asyncio.Queue] = None

    async def add_text(self, text: str) -> None:
        if self.queue is None:
            self.queue = asyncio.Queue()
        self.buffer += text
        if len(self.buffer) >= self.min_chars or sentence_end_pattern.search(self.buffer):
            await self.queue.put(self.buffer)
            self.buffer = ""

    async def flush(self) -> None:
        if self.queue is None:
            self.queue = asyncio.Queue()
        if self.buffer:
            await self.queue.put(self.buffer)
            self.buffer = ""
        await self.queue.put(None)  # sentinel

    async def text_generator(self) -> AsyncIterator[str]:
        if self.queue is None:
            self.queue = asyncio.Queue()
        while True:
            text = await self.queue.get()
            if text is None:
                break
            yield text


async def streaming_text_to_speech_google(
    text_generator: AsyncIterator[str],
    voice_name: str = "en-US-Chirp3-HD-Charon",
    language_code: str = "en-US",
) -> AsyncIterator[bytes]:
    """Streaming TTS with Google Cloud.

    Feeds text chunks from *text_generator* into Google's Streaming
    Synthesize API and yields audio chunks as they become available.

    This dramatically reduces time-to-first-audio compared to
    batch synthesis.

    Parameters
    ----------
    text_generator : AsyncIterator[str]
        Produces text fragments (e.g. from ``StreamingTTSBuffer``).
    voice_name : str
        Google Cloud voice identifier.
    language_code : str
        BCP-47 language code.

    Yields
    ------
    bytes
        PCM audio chunks (24 kHz).
    """
    import queue
    import threading

    from google.cloud import texttospeech_v1beta1 as texttospeech

    logger.info("Streaming TTS — voice: %s", voice_name)

    loop = asyncio.get_running_loop()

    def _create_client():
        client = texttospeech.TextToSpeechClient()
        streaming_audio_config = texttospeech.StreamingAudioConfig(
            audio_encoding=texttospeech.AudioEncoding.PCM,
            sample_rate_hertz=24000,
        )
        streaming_config = texttospeech.StreamingSynthesizeConfig(
            voice=texttospeech.VoiceSelectionParams(
                name=voice_name,
                language_code=language_code,
            ),
            streaming_audio_config=streaming_audio_config,
        )
        return client, streaming_config

    client, streaming_config = await asyncio.to_thread(_create_client)

    text_q: queue.Queue = queue.Queue()
    audio_q: asyncio.Queue = asyncio.Queue()

    # Feed the synchronous queue from the async text generator
    async def _feed():
        try:
            async for text in text_generator:
                text_q.put(text)
            text_q.put(None)
        except Exception as exc:
            logger.error("Error feeding text queue: %s", exc)
            text_q.put(None)

    feed_task = asyncio.create_task(_feed())

    def _request_gen(config, tq):
        # First request: config only
        yield texttospeech.StreamingSynthesizeRequest(streaming_config=config)
        while True:
            try:
                chunk = tq.get(timeout=0.1)
                if chunk is None:
                    break
                filtered = remove_markdown(chunk)
                yield texttospeech.StreamingSynthesizeRequest(
                    input=texttospeech.StreamingSynthesisInput(text=filtered),
                )
            except Exception:
                continue

    def _stream_synthesize():
        try:
            for response in client.streaming_synthesize(_request_gen(streaming_config, text_q)):
                if response.audio_content:
                    asyncio.run_coroutine_threadsafe(
                        audio_q.put(response.audio_content), loop,
                    )
        except Exception as exc:
            logger.error("Streaming synthesis error: %s", exc)
        finally:
            asyncio.run_coroutine_threadsafe(audio_q.put(None), loop)

    synth_thread = threading.Thread(target=_stream_synthesize, daemon=True)
    synth_thread.start()

    while True:
        audio_chunk = await audio_q.get()
        if audio_chunk is None:
            break
        yield audio_chunk

    await feed_task
    synth_thread.join(timeout=10)
    logger.info("Streaming TTS completed")
