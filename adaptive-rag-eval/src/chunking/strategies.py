"""
Multiple chunk splitting strategies for RAG.

Strategies implemented:
1. FixedSizeChunker - fixed character/token size with overlap
2. SentenceChunker - group N sentences with overlap
3. SemanticChunker - semantic similarity-based splitting (break where similarity drops)
4. RecursiveChunker - recursively split by separators (paragraph -> sentence -> char)
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Callable

import numpy as np


@dataclass
class Chunk:
    """A single text chunk with metadata."""
    text: str
    chunk_id: str
    doc_id: str
    start_idx: int = 0
    end_idx: int = 0
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.text[:50].replace("\n", " ")
        return f"Chunk(id={self.chunk_id}, len={len(self.text)}, preview='{preview}...')"


class BaseChunker(ABC):
    """Abstract base class for all chunkers."""

    name: str = "base"

    def __init__(self, **kwargs):
        self.config = kwargs

    @abstractmethod
    def split(self, text: str, doc_id: str = "doc_0") -> List[Chunk]:
        """Split text into chunks."""
        ...

    def _make_chunk(self, text: str, doc_id: str, idx: int,
                    start: int = 0, end: int = 0, **meta) -> Chunk:
        return Chunk(
            text=text.strip(),
            chunk_id=f"{doc_id}_chunk_{idx:04d}",
            doc_id=doc_id,
            start_idx=start,
            end_idx=end,
            metadata={**meta, "chunker": self.name},
        )


# ---------------------------------------------------------------------------
# 1. Fixed Size Chunker
# ---------------------------------------------------------------------------
class FixedSizeChunker(BaseChunker):
    """Split by fixed character count with sliding overlap."""

    name = "fixed_size"

    def __init__(self, chunk_size: int = 256, chunk_overlap: int = 50, **kwargs):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str, doc_id: str = "doc_0") -> List[Chunk]:
        chunks = []
        if not text.strip():
            return chunks
        start = 0
        idx = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            # Try to break at sentence boundary near end
            if end < text_len:
                boundary = self._find_boundary(text, start, end)
                if boundary > start + self.chunk_size // 2:
                    end = boundary
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append(self._make_chunk(chunk_text, doc_id, idx, start, end))
                idx += 1
            if end >= text_len:
                break
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        return chunks

    @staticmethod
    def _find_boundary(text: str, start: int, end: int) -> int:
        """Find nearest sentence-ending punctuation before end."""
        for i in range(end, start, -1):
            if text[i - 1] in "。！？.!?\n":
                return i
        return end


# ---------------------------------------------------------------------------
# 2. Sentence Chunker
# ---------------------------------------------------------------------------
class SentenceChunker(BaseChunker):
    """Group N sentences per chunk with sentence-level overlap."""

    name = "sentence"

    SENTENCE_PATTERN = re.compile(r"[^。！？.!?]+[。！？.!?]?")

    def __init__(self, chunk_size: int = 3, chunk_overlap: int = 1, **kwargs):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
        self.num_sentences = chunk_size
        self.overlap = chunk_overlap

    def split(self, text: str, doc_id: str = "doc_0") -> List[Chunk]:
        sentences = [s.strip() for s in self.SENTENCE_PATTERN.findall(text) if s.strip()]
        if not sentences:
            return []
        chunks = []
        idx = 0
        i = 0
        while i < len(sentences):
            group = sentences[i:i + self.num_sentences]
            chunk_text = " ".join(group)
            if chunk_text.strip():
                chunks.append(self._make_chunk(chunk_text, doc_id, idx))
                idx += 1
            i += self.num_sentences - self.overlap
            if self.num_sentences - self.overlap <= 0:
                break
        return chunks


# ---------------------------------------------------------------------------
# 3. Semantic Chunker
# ---------------------------------------------------------------------------
class SemanticChunker(BaseChunker):
    """
    Semantic similarity-based chunking.
    Split sentences into groups where adjacent sentence embeddings
    have similarity below a threshold.
    """

    name = "semantic"

    def __init__(self, threshold: float = 0.7, min_chunk_size: int = 100,
                 embedding_fn: Optional[Callable] = None, **kwargs):
        super().__init__(threshold=threshold, min_chunk_size=min_chunk_size, **kwargs)
        self.threshold = threshold
        self.min_chunk_size = min_chunk_size
        self._embedding_fn = embedding_fn

    def set_embedding_fn(self, fn: Callable):
        self._embedding_fn = fn

    def split(self, text: str, doc_id: str = "doc_0") -> List[Chunk]:
        sentences = [s.strip() for s in SentenceChunker.SENTENCE_PATTERN.findall(text) if s.strip()]
        if not sentences:
            return []
        if len(sentences) == 1:
            return [self._make_chunk(sentences[0], doc_id, 0)]

        # If no embedding function, fall back to character-based heuristic
        if self._embedding_fn is None:
            return self._fallback_split(sentences, doc_id)

        embeddings = self._embedding_fn(sentences)
        embeddings = np.array(embeddings)
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        embeddings = embeddings / norms

        # Compute cosine similarity between consecutive sentences
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = float(np.dot(embeddings[i], embeddings[i + 1]))
            similarities.append(sim)

        # Find break points where similarity < threshold
        chunks = []
        idx = 0
        current_group = [sentences[0]]
        current_len = len(sentences[0])

        for i, sim in enumerate(similarities):
            next_sent = sentences[i + 1]
            if sim < self.threshold and current_len >= self.min_chunk_size:
                # Break here
                chunk_text = " ".join(current_group)
                chunks.append(self._make_chunk(chunk_text, doc_id, idx))
                idx += 1
                current_group = [next_sent]
                current_len = len(next_sent)
            else:
                current_group.append(next_sent)
                current_len += len(next_sent)

        if current_group:
            chunk_text = " ".join(current_group)
            chunks.append(self._make_chunk(chunk_text, doc_id, idx))

        return chunks

    def _fallback_split(self, sentences: List[str], doc_id: str) -> List[Chunk]:
        """Fallback: group sentences until min_chunk_size reached."""
        chunks = []
        idx = 0
        current = []
        current_len = 0
        for sent in sentences:
            current.append(sent)
            current_len += len(sent)
            if current_len >= self.min_chunk_size:
                chunks.append(self._make_chunk(" ".join(current), doc_id, idx))
                idx += 1
                current = []
                current_len = 0
        if current:
            chunks.append(self._make_chunk(" ".join(current), doc_id, idx))
        return chunks


# ---------------------------------------------------------------------------
# 4. Recursive Chunker
# ---------------------------------------------------------------------------
class RecursiveChunker(BaseChunker):
    """
    Recursively split by separators in priority order.
    Separators: ["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
    """

    name = "recursive"

    DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", ".", "!", "?", ";", "；", " ", ""]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50,
                 separators: Optional[List[str]] = None, **kwargs):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    def split(self, text: str, doc_id: str = "doc_0") -> List[Chunk]:
        pieces = self._recursive_split(text, self.separators)
        # Merge small pieces and split large ones
        chunks = []
        idx = 0
        current = ""
        for piece in pieces:
            if not piece.strip():
                continue
            if len(current) + len(piece) <= self.chunk_size:
                current += piece
            else:
                if current.strip():
                    chunks.append(self._make_chunk(current, doc_id, idx))
                    idx += 1
                # If piece itself is too big, force split
                if len(piece) > self.chunk_size:
                    sub = FixedSizeChunker(self.chunk_size, self.chunk_overlap).split(piece, doc_id)
                    for c in sub:
                        c.chunk_id = f"{doc_id}_chunk_{idx:04d}"
                        chunks.append(c)
                        idx += 1
                    current = ""
                else:
                    # Start new with overlap from previous
                    if current:
                        overlap_text = current[-self.chunk_overlap:]
                        current = overlap_text + piece
                    else:
                        current = piece
        if current.strip():
            chunks.append(self._make_chunk(current, doc_id, idx))
        return chunks

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if not separators:
            return [text]
        sep = separators[0]
        if sep == "":
            # Character-level split
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        if sep in text:
            parts = text.split(sep)
            result = []
            for part in parts:
                if len(part) > self.chunk_size:
                    result.extend(self._recursive_split(part, separators[1:]))
                else:
                    result.append(part + sep)
            return result
        return self._recursive_split(text, separators[1:])


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
CHUNKER_REGISTRY = {
    "fixed_size": FixedSizeChunker,
    "sentence": SentenceChunker,
    "semantic": SemanticChunker,
    "recursive": RecursiveChunker,
}


def get_chunker(name: str, **kwargs) -> BaseChunker:
    """Factory function to get a chunker by name."""
    if name not in CHUNKER_REGISTRY:
        raise ValueError(f"Unknown chunker: {name}. Available: {list(CHUNKER_REGISTRY.keys())}")
    return CHUNKER_REGISTRY[name](**kwargs)
