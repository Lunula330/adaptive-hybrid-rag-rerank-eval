"""
Dense (vector) retriever using sentence-transformers embeddings.
Supports FAISS or pure numpy cosine similarity.
"""
from __future__ import annotations

from typing import List, Optional, Tuple, Callable

import numpy as np


class DenseRetriever:
    """
    Dense embedding-based retriever.
    Uses cosine similarity over pre-computed chunk embeddings.
    Can use FAISS if available, otherwise falls back to numpy.
    """

    def __init__(self, embedding_fn: Optional[Callable] = None,
                 dimension: int = 768, use_faiss: bool = True):
        """
        Args:
            embedding_fn: function that takes list of strings -> np.array of embeddings
            dimension: embedding dimension
            use_faiss: whether to use FAISS index if available
        """
        self.embedding_fn = embedding_fn
        self.dimension = dimension
        self._use_faiss = use_faiss
        self._index = None
        self._chunk_embeddings: Optional[np.ndarray] = None
        self._corpus: List[str] = []
        self._chunk_ids: List[str] = []
        self._faiss_index = None

        if use_faiss:
            try:
                import faiss
                self._faiss_available = True
            except ImportError:
                self._faiss_available = False
                self._use_faiss = False
        else:
            self._faiss_available = False

    def index(self, texts: List[str], chunk_ids: Optional[List[str]] = None,
              embeddings: Optional[np.ndarray] = None):
        """
        Build dense index.
        If embeddings provided, use them directly; otherwise compute via embedding_fn.
        """
        self._corpus = texts
        self._chunk_ids = chunk_ids or [f"chunk_{i}" for i in range(len(texts))]

        if embeddings is not None:
            self._chunk_embeddings = np.array(embeddings, dtype=np.float32)
        elif self.embedding_fn is not None:
            self._chunk_embeddings = np.array(self.embedding_fn(texts), dtype=np.float32)
        else:
            raise ValueError("Either embeddings or embedding_fn must be provided.")

        # Normalize for cosine similarity
        norms = np.linalg.norm(self._chunk_embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        self._chunk_embeddings = self._chunk_embeddings / norms

        if self._use_faiss and self._faiss_available:
            import faiss
            self._faiss_index = faiss.IndexFlatIP(self.dimension)
            self._faiss_index.add(self._chunk_embeddings)

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve top-k chunks by cosine similarity."""
        if self._chunk_embeddings is None:
            raise RuntimeError("Dense index not built. Call index() first.")
        if self.embedding_fn is None:
            raise RuntimeError("embedding_fn not set.")

        query_emb = np.array(self.embedding_fn([query]), dtype=np.float32)
        query_norm = np.linalg.norm(query_emb)
        if query_norm > 0:
            query_emb = query_emb / query_norm

        if self._use_faiss and self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query_emb, min(top_k, len(self._chunk_ids)))
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    results.append((self._chunk_ids[idx], float(score)))
            return results
        else:
            # Numpy cosine similarity
            similarities = np.dot(self._chunk_embeddings, query_emb[0])
            top_indices = np.argsort(similarities)[::-1][:top_k]
            return [(self._chunk_ids[i], float(similarities[i])) for i in top_indices]

    def retrieve_with_text(self, query: str, top_k: int = 10) -> List[Tuple[str, str, float]]:
        """Retrieve and return (chunk_id, text, score)."""
        results = self.retrieve(query, top_k)
        id_to_text = {cid: txt for cid, txt in zip(self._chunk_ids, self._corpus)}
        return [(cid, id_to_text.get(cid, ""), score) for cid, score in results]

    @property
    def corpus_size(self) -> int:
        return len(self._corpus)
