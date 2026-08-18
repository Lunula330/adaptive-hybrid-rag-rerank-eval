"""
Hybrid Retriever: combines BM25 (sparse) and Dense (vector) retrieval.
Supports two fusion methods:
1. RRF (Reciprocal Rank Fusion) - rank-based, no score normalization needed
2. Weighted Score Fusion - normalized score combination
"""
from __future__ import annotations

from typing import List, Tuple, Dict, Optional

from .bm25_retriever import BM25Retriever
from .dense_retriever import DenseRetriever


class HybridRetriever:
    """
    Hybrid retrieval combining BM25 and dense embeddings.

    Fusion methods:
    - "rrf": Reciprocal Rank Fusion (recommended, robust to score scale differences)
    - "weighted_score": Linear combination of normalized scores
    """

    def __init__(self, bm25_retriever: BM25Retriever,
                 dense_retriever: DenseRetriever,
                 bm25_weight: float = 0.5,
                 dense_weight: float = 0.5,
                 fusion_method: str = "rrf",
                 rrf_k: int = 60):
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.fusion_method = fusion_method
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 20,
                 candidate_k: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Retrieve using hybrid fusion.

        Args:
            query: search query
            top_k: final number of results
            candidate_k: number of candidates from each retriever (default: top_k * 2)
        """
        if candidate_k is None:
            candidate_k = top_k * 2

        bm25_results = self.bm25.retrieve(query, candidate_k)
        dense_results = self.dense.retrieve(query, candidate_k)

        if self.fusion_method == "rrf":
            return self._rrf_fusion(bm25_results, dense_results, top_k)
        elif self.fusion_method == "weighted_score":
            return self._weighted_score_fusion(bm25_results, dense_results, top_k)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")

    def _rrf_fusion(self, bm25_results: List[Tuple[str, float]],
                    dense_results: List[Tuple[str, float]],
                    top_k: int) -> List[Tuple[str, float]]:
        """Reciprocal Rank Fusion."""
        scores: Dict[str, float] = {}

        for rank, (cid, _) in enumerate(bm25_results):
            scores[cid] = scores.get(cid, 0.0) + self.bm25_weight * (1.0 / (self.rrf_k + rank + 1))

        for rank, (cid, _) in enumerate(dense_results):
            scores[cid] = scores.get(cid, 0.0) + self.dense_weight * (1.0 / (self.rrf_k + rank + 1))

        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]

    def _weighted_score_fusion(self, bm25_results: List[Tuple[str, float]],
                               dense_results: List[Tuple[str, float]],
                               top_k: int) -> List[Tuple[str, float]]:
        """Min-max normalized weighted score fusion."""
        scores: Dict[str, float] = {}

        # Normalize BM25 scores
        if bm25_results:
            bm25_scores = [s for _, s in bm25_results]
            bm25_min, bm25_max = min(bm25_scores), max(bm25_scores)
            bm25_range = bm25_max - bm25_min if bm25_max > bm25_min else 1.0
            for cid, score in bm25_results:
                norm = (score - bm25_min) / bm25_range
                scores[cid] = scores.get(cid, 0.0) + self.bm25_weight * norm

        # Normalize dense scores
        if dense_results:
            dense_scores = [s for _, s in dense_results]
            dense_min, dense_max = min(dense_scores), max(dense_scores)
            dense_range = dense_max - dense_min if dense_max > dense_min else 1.0
            for cid, score in dense_results:
                norm = (score - dense_min) / dense_range
                scores[cid] = scores.get(cid, 0.0) + self.dense_weight * norm

        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]

    def retrieve_with_text(self, query: str, top_k: int = 20) -> List[Tuple[str, str, float]]:
        """Retrieve and return (chunk_id, text, score)."""
        results = self.retrieve(query, top_k)
        # Combine corpus from both retrievers (they share the same corpus)
        id_to_text = {}
        for cid, txt in zip(self.bm25._chunk_ids, self.bm25._corpus):
            id_to_text[cid] = txt
        return [(cid, id_to_text.get(cid, ""), score) for cid, score in results]
