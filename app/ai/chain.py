"""
ExpertBot — Conversational retrieval chain.

Wraps a LangChain *history-aware retriever* so that follow-up questions
are automatically reformulated before querying the vector store.
"""

import logging

from langchain.chains import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


class ConversationalChain:
    """History-aware retrieval chain."""

    def __init__(
        self,
        retriever,
        model_name: str = "gpt-3.5-turbo",
        temperature: float = 0,
        max_tokens: int = 512,
    ):
        self.retriever = retriever
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.chain = self._build()

    def _build(self):
        llm = ChatOpenAI(
            model_name=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                MessagesPlaceholder(variable_name="chat_history"),
                ("user", "{input}"),
                (
                    "user",
                    "Given the conversation above and the latest question, "
                    "reformulate the question so that it is self-contained "
                    "and directly usable for a document search. "
                    "Include relevant keywords and synonyms.",
                ),
            ]
        )
        return create_history_aware_retriever(llm, self.retriever, prompt)

    def run(self, input_text: str, chat_history: list):
        """Invoke the chain and return the retrieved documents."""
        return self.chain.invoke(
            {"input": input_text, "chat_history": chat_history}
        )
