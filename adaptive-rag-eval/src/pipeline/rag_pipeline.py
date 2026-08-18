"""
RAG Pipeline: orchestrates chunking, indexing, retrieval, reranking, query rewrite, generation.

This is the main entry point that ties all components together.
Supports configurable ablation of each component.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable

import numpy as np

from ..chunking import BaseChunker, FixedSizeChunker, get_chunker, Chunk
from ..retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from ..rerankers import CrossEncoderReranker
from ..query_rewrite import QueryRewriter, RuleBasedRewriter


@dataclass
class PipelineConfig:
    """Configuration for RAG Pipeline."""
    # Chunking
    chunker_name: str = "fixed_size"
    chunker_kwargs: dict = field(default_factory=lambda: {"chunk_size": 256, "chunk_overlap": 50})

    # Retrieval
    use_bm25: bool = True
    use_dense: bool = True
    top_k: int = 20
    hybrid_fusion: str = "rrf"  # "rrf" | "weighted_score"
    bm25_weight: float = 0.5
    dense_weight: float = 0.5

    # Reranker
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_n: int = 5
    reranker_device: str = "cpu"

    # Query Rewrite
    use_query_rewrite: bool = False
    rewrite_method: str = "rule_based"  # "rule_based" | "llm" | "hyde"

    # Embedding
    embedding_model: str = "shibing624/text2vec-base-chinese"
    embedding_device: str = "cpu"

    # LLM
    llm_fn: Optional[Callable] = None
    llm_provider: str = "mock"  # "mock" | "openai" | "local"


class RAGPipeline:
    """
    Full RAG pipeline with configurable components.

    Usage:
        config = PipelineConfig(use_bm25=True, use_dense=True, use_reranker=True)
        pipeline = RAGPipeline(config)
        pipeline.index_documents(documents)
        results = pipeline.query("What is X?")
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.chunker: Optional[BaseChunker] = None
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.dense_retriever: Optional[DenseRetriever] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None
        self.reranker: Optional[CrossEncoderReranker] = None
        self.query_rewriter: Optional[QueryRewriter] = None
        self._embedding_fn: Optional[Callable] = None
        self._chunks: List[Chunk] = []
        self._chunk_texts: List[str] = []
        self._chunk_ids: List[str] = []
        self._initialized = False

    def _lazy_init(self):
        """Lazy initialize all components."""
        if self._initialized:
            return

        # 1. Chunker
        self.chunker = get_chunker(self.config.chunker_name, **self.config.chunker_kwargs)

        # 2. Embedding function
        self._embedding_fn = self._get_embedding_fn()

        # 3. Retrievers
        if self.config.use_bm25:
            self.bm25_retriever = BM25Retriever(language="zh")

        if self.config.use_dense:
            self.dense_retriever = DenseRetriever(
                embedding_fn=self._embedding_fn,
                use_faiss=False,  # Use numpy for portability
            )

        if self.config.use_bm25 and self.config.use_dense:
            self.hybrid_retriever = HybridRetriever(
                bm25_retriever=self.bm25_retriever,
                dense_retriever=self.dense_retriever,
                bm25_weight=self.config.bm25_weight,
                dense_weight=self.config.dense_weight,
                fusion_method=self.config.hybrid_fusion,
            )

        # 4. Reranker
        if self.config.use_reranker:
            self.reranker = CrossEncoderReranker(
                model_name=self.config.reranker_model,
                device=self.config.reranker_device,
            )

        # 5. Query Rewriter
        if self.config.use_query_rewrite:
            if self.config.rewrite_method == "rule_based":
                self.query_rewriter = RuleBasedRewriter()
            elif self.config.rewrite_method == "llm" and self.config.llm_fn:
                from ..query_rewrite import LLMQueryRewriter
                self.query_rewriter = LLMQueryRewriter(llm_fn=self.config.llm_fn)
            elif self.config.rewrite_method == "hyde" and self.config.llm_fn:
                from ..query_rewrite import HyDERewriter
                self.query_rewriter = HyDERewriter(llm_fn=self.config.llm_fn)
            else:
                self.query_rewriter = RuleBasedRewriter()

        self._initialized = True

    def _get_embedding_fn(self) -> Callable:
        """Get embedding function using sentence-transformers."""
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.config.embedding_model, device=self.config.embedding_device)

            def embed(texts: List[str]) -> np.ndarray:
                return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

            return embed
        except ImportError:
            # Fallback: character n-gram TF-IDF embedding.
            # Char n-grams capture sub-word / morphological similarity,
            # which is complementary to BM25's word-level exact matching.
            # This simulates dense semantic retrieval's ability to match
            # paraphrases and related terms without exact word overlap.
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 4),
                max_features=2048,
                min_df=1,
                sublinear_tf=True,
            )
            self._tfidf_fitted = False

            def embed_fallback(texts: List[str]) -> np.ndarray:
                if not self._tfidf_fitted:
                    self._tfidf.fit(texts)
                    self._tfidf_fitted = True
                return self._tfidf.transform(texts).toarray()

            return embed_fallback

    def index_documents(self, documents: List[Tuple[str, str]]):
        """
        Index documents.

        Args:
            documents: list of (doc_id, text) tuples
        """
        self._lazy_init()

        # Chunk all documents
        self._chunks = []
        for doc_id, text in documents:
            chunks = self.chunker.split(text, doc_id)
            self._chunks.extend(chunks)

        self._chunk_texts = [c.text for c in self._chunks]
        self._chunk_ids = [c.chunk_id for c in self._chunks]

        # Build indexes
        if self.bm25_retriever:
            self.bm25_retriever.index(self._chunk_texts, self._chunk_ids)

        if self.dense_retriever:
            embeddings = self._embedding_fn(self._chunk_texts)
            self.dense_retriever.index(self._chunk_texts, self._chunk_ids, embeddings)

    def query(self, query: str, return_contexts: bool = True) -> Dict:
        """
        Execute a full RAG query.

        Returns:
            dict with:
            - query: original query
            - rewritten_queries: list of rewritten queries (if query rewrite enabled)
            - retrieved_ids: list of retrieved chunk IDs (after rerank if enabled)
            - retrieved_texts: list of retrieved chunk texts
            - retrieved_scores: list of scores
            - answer: generated answer (if LLM available)
            - raw_retrieved_ids: pre-rerank retrieved IDs (for evaluation)
        """
        self._lazy_init()

        # 1. Query Rewrite
        rewritten_queries = [query]
        if self.query_rewriter:
            rewritten_queries = self.query_rewriter.rewrite(query)

        # 2. Retrieve (use all rewritten queries, merge results)
        all_results = {}
        for q in rewritten_queries:
            results = self._retrieve(q)
            for cid, text, score in results:
                if cid not in all_results or score > all_results[cid][1]:
                    all_results[cid] = (text, score)

        # Sort by score
        sorted_results = sorted(all_results.items(), key=lambda x: x[1][1], reverse=True)
        raw_ids = [cid for cid, _ in sorted_results[:self.config.top_k]]
        raw_docs = [(cid, txt, score) for cid, (txt, score) in sorted_results[:self.config.top_k]]

        # 3. Rerank
        final_docs = raw_docs
        if self.reranker and raw_docs:
            final_docs = self.reranker.rerank(query, raw_docs, top_n=self.config.reranker_top_n)

        final_ids = [cid for cid, _, _ in final_docs]
        final_texts = [txt for _, txt, _ in final_docs]
        final_scores = [score for _, _, score in final_docs]

        # 4. Generate answer (if LLM available)
        answer = ""
        if self.config.llm_fn and final_texts:
            answer = self._generate_answer(query, final_texts)

        return {
            "query": query,
            "rewritten_queries": rewritten_queries,
            "retrieved_ids": final_ids,
            "retrieved_texts": final_texts,
            "retrieved_scores": final_scores,
            "raw_retrieved_ids": raw_ids,
            "answer": answer,
        }

    def _retrieve(self, query: str) -> List[Tuple[str, str, float]]:
        """Retrieve using the configured retriever."""
        if self.hybrid_retriever:
            return self.hybrid_retriever.retrieve_with_text(query, self.config.top_k)
        elif self.bm25_retriever and not self.config.use_dense:
            return self.bm25_retriever.retrieve_with_text(query, self.config.top_k)
        elif self.dense_retriever and not self.config.use_bm25:
            return self.dense_retriever.retrieve_with_text(query, self.config.top_k)
        else:
            return []

    def _generate_answer(self, query: str, contexts: List[str]) -> str:
        """Generate answer using LLM."""
        context_text = "\n".join([f"[{i+1}] {ctx}" for i, ctx in enumerate(contexts)])
        prompt = f"""请基于以下参考资料回答用户问题。如果参考资料中没有相关信息，请回答"根据现有资料无法回答"。

参考资料：
{context_text}

用户问题：{query}

回答："""
        return self.config.llm_fn(prompt).strip()

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """Get chunk by ID."""
        for c in self._chunks:
            if c.chunk_id == chunk_id:
                return c
        return None

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    @property
    def component_summary(self) -> str:
        """Get a human-readable summary of active components."""
        parts = []
        parts.append(f"Chunker: {self.config.chunker_name}")
        if self.config.use_bm25 and self.config.use_dense:
            parts.append(f"Retrieval: Hybrid ({self.config.hybrid_fusion})")
        elif self.config.use_bm25:
            parts.append("Retrieval: BM25 only")
        elif self.config.use_dense:
            parts.append("Retrieval: Dense only")
        if self.config.use_reranker:
            parts.append(f"Reranker: {self.config.reranker_model}")
        if self.config.use_query_rewrite:
            parts.append(f"Query Rewrite: {self.config.rewrite_method}")
        return " | ".join(parts)
