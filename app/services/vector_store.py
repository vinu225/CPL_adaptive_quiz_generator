"""
ChromaDB vector store manager.

Manages per-session collections, handles document upserts, and exposes
query / full-fetch methods used by the hybrid retriever.
"""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class VectorStore:
    """Thin wrapper around a ChromaDB PersistentClient."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        self._model_name = settings.EMBEDDING_MODEL
        self._embed_fn_instance = None
        logger.info(
            "ChromaDB initialised (persist=%s, model=%s)",
            settings.CHROMA_PERSIST_DIR,
            settings.EMBEDDING_MODEL,
        )

    @property
    def _embed_fn(self):
        """Lazy-load the embedding function on first use."""
        if self._embed_fn_instance is None:
            logger.info("Loading embedding model '%s' ...", self._model_name)
            self._embed_fn_instance = (
                embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=self._model_name,
                )
            )
            logger.info("Embedding model loaded.")
        return self._embed_fn_instance

    # ── Collection helpers ───────────────────────────────────────────────

    def _collection_name(self, session_id: str) -> str:
        """Deterministic collection name per session."""
        # ChromaDB collection names: 3-63 chars, [a-zA-Z0-9_-]
        safe = session_id.replace("-", "_")[:55]
        return f"sess_{safe}"

    def _get_collection(self, session_id: str) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            name=self._collection_name(session_id),
            embedding_function=self._embed_fn,  # type: ignore[arg-type]
            metadata={"hnsw:space": "cosine"},
        )

    # ── Public API ───────────────────────────────────────────────────────

    def add_chunks(self, session_id: str, chunks: list[dict]) -> int:
        """
        Upsert document chunks into the session's collection.

        Parameters
        ----------
        session_id : str
        chunks : list[dict]
            Each dict must have keys ``id``, ``text``, ``metadata``.

        Returns
        -------
        int
            Number of chunks upserted.
        """
        if not chunks:
            return 0

        collection = self._get_collection(session_id)
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )
        logger.info(
            "Upserted %d chunks into collection '%s'",
            len(chunks),
            self._collection_name(session_id),
        )
        return len(chunks)

    def query_similar(
        self,
        session_id: str,
        query_text: str,
        n_results: int = 20,
        include_embeddings: bool = False,
    ) -> Any:
        """
        Query the session collection for nearest neighbours.

        Returns
        -------
        QueryResult
            ChromaDB query result with keys:
            ``ids``, ``documents``, ``distances``, ``metadatas``,
            and optionally ``embeddings``.
        """
        collection = self._get_collection(session_id)
        includes: list[str] = ["documents", "distances", "metadatas"]
        if include_embeddings:
            includes.append("embeddings")

        count = collection.count()
        effective_n = min(n_results, count) if count > 0 else 1

        results = collection.query(
            query_texts=[query_text],
            n_results=effective_n,
            include=includes,  # type: ignore[arg-type]
        )
        return results

    def get_all_documents(
        self, session_id: str
    ) -> dict[str, Any]:
        """
        Fetch every document in the session collection (with embeddings).

        Used by the retriever for BM25 indexing and MMR re-ranking.
        """
        collection = self._get_collection(session_id)
        count = collection.count()
        if count == 0:
            return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}

        return collection.get(
            include=["documents", "metadatas", "embeddings"],  # type: ignore[arg-type]
        )

    def collection_count(self, session_id: str) -> int:
        """Return the number of documents in a session collection."""
        collection = self._get_collection(session_id)
        return collection.count()
