"""
ExpertBot — FAISS vector-store service.

Loads PDF documents from *DOCS_DIRECTORY*, splits them into chunks,
builds (or loads) a FAISS index, and exposes a LangChain retriever.
"""

import os
import re
import logging
from glob import glob

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Manage a FAISS-backed vector store for document retrieval."""

    def __init__(
        self,
        docs_directory: str = "docs",
        index_path: str = "faiss_index",
        retriever_k: int = 4,
    ):
        self.docs_directory = docs_directory
        self.index_path = index_path
        self.retriever_k = retriever_k

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def get_retriever(self):
        """Create or load the FAISS index and return a retriever."""
        if os.path.exists(self.index_path):
            logger.info("Loading existing FAISS index from disk …")
            embeddings = OpenAIEmbeddings()
            vector_store = FAISS.load_local(
                self.index_path,
                embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            logger.info("Building a new FAISS index from documents …")
            vector_store = self._build_index()

        return vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": self.retriever_k},
        )

    def rebuild_index(self):
        """Force-rebuild the FAISS index from the document corpus."""
        vector_store = self._build_index()
        return vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": self.retriever_k},
        )

    # -----------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------

    def _build_index(self) -> FAISS:
        pdf_files = glob(os.path.join(self.docs_directory, "**/*.pdf"), recursive=True)
        if not pdf_files:
            raise FileNotFoundError(
                f"No PDF files found in '{self.docs_directory}'. "
                "Add your knowledge-base documents and restart."
            )

        logger.info("Found %d PDF file(s). Loading …", len(pdf_files))
        raw_docs = []
        for pdf in pdf_files:
            loader = PyPDFLoader(pdf)
            raw_docs.extend(loader.load())

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(raw_docs)
        logger.info("Created %d chunks from %d pages.", len(chunks), len(raw_docs))

        embeddings = OpenAIEmbeddings()
        vector_store = FAISS.from_documents(chunks, embeddings)

        logger.info("Saving FAISS index to '%s' …", self.index_path)
        vector_store.save_local(self.index_path)
        return vector_store
