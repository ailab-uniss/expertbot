"""
ExpertBot — Answer generation module.

Builds the final LLM prompt (system prompt + retrieved context + chat
history) and streams the response from the OpenAI API.
"""

import os
import logging

from openai import OpenAI
from langchain_core.messages import HumanMessage, AIMessage

logger = logging.getLogger(__name__)


def _extract_context(documents) -> str:
    """Join retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in documents)


def generate_answer(
    messages: list[dict],
    qa_chain,
    system_prompt: str,
    model: str = "gpt-4o",
):
    """
    Generate a streamed answer using the RAG pipeline.

    Parameters
    ----------
    messages : list[dict]
        The full conversation so far (``[{"role": "user"|"assistant", "content": "…"}, …]``).
    qa_chain : ConversationalChain
        The history-aware retrieval chain.
    system_prompt : str
        The configurable system prompt that defines the assistant persona.
    model : str
        The OpenAI chat model to use for the final answer.

    Returns
    -------
    openai.Stream
        A streaming completion object.
    """
    client = OpenAI()  # uses OPENAI_API_KEY env var

    query = messages[-1]["content"].strip()

    # Build LangChain-style chat history for the retriever
    chat_history = []
    for msg in messages[:-1]:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            chat_history.append(AIMessage(content=msg["content"]))

    # Retrieve relevant documents
    docs = qa_chain.run(input_text=query, chat_history=chat_history)
    context = _extract_context(docs)

    # Compose the full system message
    full_system = (
        f"{system_prompt}\n\n"
        f"### CONTEXT ###\n{context}\n### END CONTEXT ###\n\n"
        "Chat history:\n"
        + "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in messages[:-1]
        )
        + "\n### END HISTORY ###\n"
    )

    completion = client.chat.completions.create(
        model=model,
        stream=True,
        messages=[
            {"role": "system", "content": full_system},
            {"role": "user", "content": query},
        ],
    )
    return completion
