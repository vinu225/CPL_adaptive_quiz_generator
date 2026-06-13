"""
Hybrid retriever: Dense (ChromaDB) + Sparse (BM25) → RRF fusion → MMR.

Pipeline
--------
1. Dense retrieval   – query ChromaDB for ``fetch_k`` nearest neighbours.
2. Sparse retrieval  – build BM25Okapi index over *all* session chunks and
                       score the same query.
3. Reciprocal Rank Fusion (RRF) – merge both ranked lists with k=60.
4. MMR re-ranking    – greedily pick ``top_k`` results that maximise
                       relevance while penalising redundancy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from app.core.config import get_settings
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """A single chunk returned by the retriever."""
    chunk_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


# ── Retriever ────────────────────────────────────────────────────────────────

class HybridRetriever:
    """Hybrid BM25 + Dense retriever with RRF fusion and MMR diversity."""

    def __init__(self, vector_store: VectorStore) -> None:
        self._vs = vector_store

    def retrieve(
        self,
        session_id: str,
        query: str,
        top_k: int | None = None,
        fetch_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """
        Run the full hybrid retrieval pipeline.

        Parameters
        ----------
        session_id : str
        query : str
        top_k : int, optional
            Number of final diverse results (default from settings).
        fetch_k : int, optional
            Initial candidate pool size (default from settings).

        Returns
        -------
        list[RetrievedChunk]
        """
        settings = get_settings()
        top_k = top_k or settings.MMR_TOP_K
        fetch_k = fetch_k or settings.MMR_FETCH_K

        # 0. Get all docs for BM25 + MMR embeddings
        all_docs = self._vs.get_all_documents(session_id)
        all_ids: list[str] = all_docs.get("ids", [])
        all_texts: list[str] = all_docs.get("documents", [])
        all_metas: list[dict] = all_docs.get("metadatas", [])
        all_embeddings = all_docs.get("embeddings", None)

        if not all_ids:
            logger.warning("No documents in session %s", session_id)
            return []

        # 1. Dense retrieval
        dense_ranking = self._dense_retrieval(session_id, query, fetch_k)

        # 2. BM25 retrieval
        bm25_ranking = self._bm25_retrieval(
            query, all_ids, all_texts, fetch_k,
        )

        # 3. Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(
            [dense_ranking, bm25_ranking],
            k=60,
        )

        # 4. MMR re-ranking on top fused candidates
        candidate_ids = [doc_id for doc_id, _ in fused[: fetch_k]]
        final_ids = self._mmr(
            query_text=query,
            candidate_ids=candidate_ids,
            all_ids=all_ids,
            all_embeddings=all_embeddings,
            top_k=top_k,
            lambda_mult=settings.MMR_LAMBDA,
            session_id=session_id,
        )

        # Build result objects
        id_to_idx = {did: i for i, did in enumerate(all_ids)}
        fused_scores = dict(fused)
        results: list[RetrievedChunk] = []
        for doc_id in final_ids:
            idx = id_to_idx.get(doc_id)
            if idx is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=doc_id,
                    text=all_texts[idx],
                    score=fused_scores.get(doc_id, 0.0),
                    metadata=all_metas[idx] if idx < len(all_metas) else {},
                )
            )

        logger.info(
            "Hybrid retrieval for session %s: %d candidates → %d final",
            session_id, len(fused), len(results),
        )
        return results

    # ── Stage 1: Dense ───────────────────────────────────────────────────

    def _dense_retrieval(
        self, session_id: str, query: str, n: int
    ) -> list[str]:
        """Return ranked doc IDs from ChromaDB cosine search."""
        results = self._vs.query_similar(
            session_id, query, n_results=n, include_embeddings=False,
        )
        ids = results.get("ids", [[]])[0]
        return ids  # already ordered by distance (ascending)

    # ── Stage 2: BM25 ───────────────────────────────────────────────────

    @staticmethod
    def _bm25_retrieval(
        query: str,
        doc_ids: list[str],
        doc_texts: list[str],
        n: int,
    ) -> list[str]:
        """Return ranked doc IDs from BM25Okapi scoring."""
        tokenized_corpus = [doc.lower().split() for doc in doc_texts]
        tokenized_query = query.lower().split()

        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)

        scored_pairs = sorted(
            zip(doc_ids, scores), key=lambda x: x[1], reverse=True,
        )
        return [doc_id for doc_id, _ in scored_pairs[:n]]

    # ── Stage 3: Reciprocal Rank Fusion ──────────────────────────────────

    @staticmethod
    def _reciprocal_rank_fusion(
        ranked_lists: list[list[str]],
        k: int = 60,
    ) -> list[tuple[str, float]]:
        """
        Merge multiple ranked lists using RRF.

        Score(d) = Σ  1 / (k + rank(r, d))   for each ranking r.
        """
        fused_scores: dict[str, float] = {}

        for ranked_list in ranked_lists:
            for rank, doc_id in enumerate(ranked_list):
                if doc_id not in fused_scores:
                    fused_scores[doc_id] = 0.0
                fused_scores[doc_id] += 1.0 / (k + rank + 1)

        return sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)

    # ── Stage 4: MMR ────────────────────────────────────────────────────

    def _mmr(
        self,
        query_text: str,
        candidate_ids: list[str],
        all_ids: list[str],
        all_embeddings: list | None,
        top_k: int,
        lambda_mult: float,
        session_id: str,
    ) -> list[str]:
        """
        Maximal Marginal Relevance.

        Greedily selects documents maximising:
            λ · sim(query, doc) - (1-λ) · max_j sim(doc, selected_j)
        """
        if not candidate_ids or all_embeddings is None or (hasattr(all_embeddings, '__len__') and len(all_embeddings) == 0):
            return candidate_ids[:top_k]

        id_to_idx = {did: i for i, did in enumerate(all_ids)}

        # Get query embedding via ChromaDB's embedding function

        # Use the top-1 result's embedding as a proxy? No — let's compute
        # embeddings for candidates and use cosine similarity.

        # Build candidate embedding matrix
        cand_indices = [id_to_idx[cid] for cid in candidate_ids if cid in id_to_idx]
        if not cand_indices:
            return candidate_ids[:top_k]

        cand_embeddings = np.array(
            [all_embeddings[i] for i in cand_indices], dtype=np.float32,
        )

        # For the query embedding, we embed it using the same model by
        # looking at the distances from the dense retrieval pass.
        # More robust approach: use the embedding function directly.
        try:
            from chromadb.utils import embedding_functions
            settings = get_settings()
            embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=settings.EMBEDDING_MODEL,
            )
            query_embedding = np.array(
                embed_fn([query_text])[0], dtype=np.float32,
            )
        except Exception:
            logger.warning("Could not embed query for MMR, skipping diversity")
            return candidate_ids[:top_k]

        # Cosine similarities: query → each candidate
        query_sim = self._cosine_similarity_vec(query_embedding, cand_embeddings)

        # Greedy MMR selection
        selected_indices: list[int] = []
        remaining = list(range(len(cand_indices)))

        for _ in range(min(top_k, len(remaining))):
            best_idx = -1
            best_score = -float("inf")

            for idx in remaining:
                relevance = query_sim[idx]

                # Max similarity to already-selected docs
                if selected_indices:
                    sel_embeddings = cand_embeddings[selected_indices]
                    redundancy = float(
                        self._cosine_similarity_vec(
                            cand_embeddings[idx], sel_embeddings,
                        ).max()
                    )
                else:
                    redundancy = 0.0

                mmr_score = lambda_mult * relevance - (1 - lambda_mult) * redundancy

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx == -1:
                break
            selected_indices.append(best_idx)
            remaining.remove(best_idx)

        # Map back to doc IDs
        valid_cand_ids = [candidate_ids[i] for i in range(len(candidate_ids)) if candidate_ids[i] in id_to_idx]
        return [valid_cand_ids[i] for i in selected_indices]

    # ── Utilities ────────────────────────────────────────────────────────

    @staticmethod
    def _cosine_similarity_vec(
        vec: np.ndarray, matrix: np.ndarray,
    ) -> np.ndarray:
        """Cosine similarity between a single vector and a matrix of vectors."""
        vec_norm = vec / (np.linalg.norm(vec) + 1e-10)
        matrix_norms = matrix / (
            np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
        )
        return matrix_norms @ vec_norm
