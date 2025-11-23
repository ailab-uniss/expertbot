"""
ExpertBot — Automatic conversation title generation via LLM.

Mirrors the original system's ability to call the LLM to produce a
concise, descriptive title from the content of a conversation.
"""

import logging
from typing import Optional

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


async def generate_conversation_title(
    messages: list[dict[str, str]],
    model: str = "gpt-4o",
) -> Optional[str]:
    """
    Generate a short title for a conversation based on its messages.

    Parameters
    ----------
    messages : list[dict]
        Conversation messages ``[{"role": "…", "content": "…"}, …]``.
    model : str
        The OpenAI model to use (a fast, cheap model is fine here).

    Returns
    -------
    str | None
        A title (max ~60 chars) or ``None`` on failure.
    """
    try:
        client = AsyncOpenAI()  # uses OPENAI_API_KEY env var

        # Build a compact summary from the first few messages
        summary_lines = []
        for msg in messages[:10]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = msg.get("content", "")
            if len(content) > 200:
                content = content[:197] + "…"
            summary_lines.append(f"{role}: {content}")
        summary = "\n".join(summary_lines)

        response = await client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Generate a concise title (max 50 characters) for the "
                        "following conversation.  The title should capture the "
                        "main topic.  Answer with ONLY the title, no quotes."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Conversation:\n{summary}",
                },
            ],
            temperature=0.3,
            max_tokens=30,
            stream=False,
        )

        title = response.choices[0].message.content.strip().strip("\"'")
        if len(title) > 100:
            title = title[:97] + "…"

        logger.info("Generated conversation title: '%s'", title)
        return title

    except Exception as exc:
        logger.error("Title generation failed: %s", exc, exc_info=True)
        return None
