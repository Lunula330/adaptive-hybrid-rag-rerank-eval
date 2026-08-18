"""
BM25 Retriever with built-in BM25Okapi implementation (no external dependency).
Supports both Chinese (jieba if available, else char-level) and English tokenization.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Optional, Tuple

import numpy as np

try:
    import jieba
    HAS_JIEBA = True
except ImportError:
    HAS_JIEBA = False


def _tokenize(text: str, language: str = "zh") -> List[str]:
    """Tokenize text for BM25."""
    text = text.lower().strip()
    if language == "zh":
        if HAS_JIEBA:
            tokens = list(jieba.cut(text))
            tokens = [t for t in tokens if t.strip() and not re.match(r'^[^\w\u4e00-\u9fff]+$', t)]
            return tokens
        else:
            # Fallback: Chinese char-level + English words
            tokens = re.findall(r'[\u4e00-\u9fff]|[a-zA-Z0-9]+', text)
            return tokens
    else:
        tokens = re.findall(r'\b\w+\b', text)
        return tokens


class _BM25Okapi:
    """
    Built-in BM25Okapi implementation.
    Reference: Robertson & Zaragoza, "The Probabilistic Relevance Framework" (2009)
    """

    def __init__(self, corpus: List[List[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.corpus_size = len(corpus)
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.doc_freqs = []
        self.doc_len = []
        self.idf = {}
        self._initialize(corpus)

    def _initialize(self, corpus: List[List[str]]):
        nd = Counter()  # number of documents containing each term
        for document in corpus:
            self.doc_len.append(len(document))
            frequencies = Counter(document)
            self.doc_freqs.append(frequencies)
            for term, _ in frequencies.items():
                nd[term] += 1
        self.avgdl = sum(self.doc_len) / self.corpus_size if self.corpus_size > 0 else 0

        # Compute IDF
        for term, freq in nd.items():
            # BM25+ IDF with epsilon smoothing
            idf = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1)
            self.idf[term] = idf

        # Handle negative IDF terms (very common terms)
        if self.epsilon > 0:
            idf_vals = list(self.idf.values())
            if idf_vals:
                avg_idf = sum(idf_vals) / len(idf_vals)
                for term in self.idf:
                    if self.idf[term] < 0:
                        self.idf[term] = self.epsilon * avg_idf

    def get_scores(self, query: List[str]) -> np.ndarray:
        """Compute BM25 scores for all documents."""
        scores = np.zeros(self.corpus_size)
        for i in range(self.corpus_size):
            score = 0.0
            doc_freq = self.doc_freqs[i]
            dl = self.doc_len[i]
            for term in query:
                if term not in doc_freq:
                    continue
                freq = doc_freq[term]
                idf = self.idf.get(term, 0.0)
                # BM25 term score
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl if self.avgdl > 0 else 1))
                score += idf * (numerator / denominator)
            scores[i] = score
        return scores


class BM25Retriever:
    """
    BM25 sparse retriever with built-in implementation.
    """

    def __init__(self, language: str = "zh", k1: float = 1.5, b: float = 0.75):
        self.language = language
        self.k1 = k1
        self.b = b
        self._bm25 = None
        self._corpus: List[str] = []
        self._chunk_ids: List[str] = []
        self._tokenized_corpus: List[List[str]] = []

    def index(self, texts: List[str], chunk_ids: Optional[List[str]] = None):
        """Build BM25 index from a list of texts."""
        self._corpus = texts
        self._chunk_ids = chunk_ids or [f"chunk_{i}" for i in range(len(texts))]
        self._tokenized_corpus = [_tokenize(t, self.language) for t in texts]
        self._bm25 = _BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieve top-k chunks for a query.
        Returns list of (chunk_id, score) tuples sorted by score descending.
        """
        if self._bm25 is None:
            raise RuntimeError("BM25 index not built. Call index() first.")
        tokenized_query = _tokenize(query, self.language)
        scores = self._bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self._chunk_ids[idx], float(scores[idx])))
        return results

    def retrieve_with_text(self, query: str, top_k: int = 10) -> List[Tuple[str, str, float]]:
        """Retrieve and return (chunk_id, text, score)."""
        results = self.retrieve(query, top_k)
        id_to_text = {cid: txt for cid, txt in zip(self._chunk_ids, self._corpus)}
        return [(cid, id_to_text.get(cid, ""), score) for cid, score in results]

    @property
    def corpus_size(self) -> int:
        return len(self._corpus)
