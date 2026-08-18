"""
RAG Evaluation Metrics.

Retrieval metrics:
- Recall@K: fraction of relevant documents retrieved in top-K
- MRR (Mean Reciprocal Rank): average of reciprocal rank of first relevant doc
- NDCG@K (Normalized Discounted Cumulative Gain): ranked quality with graded relevance

Generation metrics:
- Faithfulness: whether answer is supported by retrieved context
- Answer Relevancy: whether answer addresses the question
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable

import numpy as np


# ============================================================================
# Retrieval Metrics
# ============================================================================

def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
    """
    Recall@K: fraction of relevant documents found in top-K results.

    Args:
        retrieved_ids: list of retrieved chunk IDs in rank order
        relevant_ids: list of ground-truth relevant chunk IDs
        k: cutoff rank

    Returns:
        recall score in [0, 1]
    """
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    hits = len(top_k & relevant_set)
    return hits / len(relevant_set)


def mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """
    MRR (Mean Reciprocal Rank) for a single query.
    Reciprocal rank = 1 / rank_of_first_relevant_document.

    Args:
        retrieved_ids: ranked list of retrieved chunk IDs
        relevant_ids: set/list of relevant chunk IDs

    Returns:
        reciprocal rank (0 if no relevant doc found)
    """
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def dcg_at_k(relevance_scores: List[float], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    dcg = 0.0
    for i in range(min(k, len(relevance_scores))):
        rel = relevance_scores[i]
        # DCG = rel_i / log2(i+2)
        dcg += (2 ** rel - 1) / math.log2(i + 2)
    return dcg


def ndcg_at_k(retrieved_ids: List[str],
              relevant_ids: List[str],
              relevance_grades: Optional[Dict[str, float]] = None,
              k: int = 5) -> float:
    """
    NDCG@K (Normalized Discounted Cumulative Gain).

    If relevance_grades provided, uses graded relevance (0-3).
    Otherwise binary relevance (1 if relevant, 0 otherwise).

    Args:
        retrieved_ids: ranked retrieved chunk IDs
        relevant_ids: ground-truth relevant chunk IDs
        relevance_grades: optional dict mapping chunk_id -> relevance grade [0,3]
        k: cutoff rank

    Returns:
        NDCG score in [0, 1]
    """
    if not relevant_ids:
        return 0.0

    # Build relevance scores for retrieved docs
    if relevance_grades:
        retrieved_relevance = [relevance_grades.get(did, 0.0) for did in retrieved_ids[:k]]
        # Ideal: sort all relevant docs by grade descending
        ideal_relevance = sorted(relevance_grades.values(), reverse=True)[:k]
    else:
        relevant_set = set(relevant_ids)
        retrieved_relevance = [1.0 if did in relevant_set else 0.0 for did in retrieved_ids[:k]]
        ideal_relevance = [1.0] * min(len(relevant_ids), k)

    dcg = dcg_at_k(retrieved_relevance, k)
    idcg = dcg_at_k(ideal_relevance, k)

    if idcg == 0:
        return 0.0
    return dcg / idcg


# ============================================================================
# Generation Metrics
# ============================================================================

def faithfulness(answer: str, contexts: List[str],
                 llm_fn: Optional[Callable] = None) -> float:
    """
    Faithfulness: measures whether the answer is supported by the retrieved context.

    Implementation:
    - If llm_fn provided: use LLM to judge each claim in answer against context
    - Fallback: lexical overlap-based approximation (claim keywords in context)

    Returns:
        faithfulness score in [0, 1]
    """
    if not answer or not contexts:
        return 0.0

    if llm_fn is not None:
        return _faithfulness_llm(answer, contexts, llm_fn)
    return _faithfulness_lexical(answer, contexts)


def _faithfulness_llm(answer: str, contexts: List[str], llm_fn: Callable) -> float:
    """LLM-based faithfulness evaluation."""
    context_text = "\n".join([f"[{i+1}] {ctx}" for i, ctx in enumerate(contexts)])
    prompt = f"""请判断以下回答是否完全基于给定的上下文内容，没有编造或引入上下文之外的信息。

上下文：
{context_text}

回答：{answer}

请逐条分析回答中的每个声明是否被上下文支持。
最后输出一个0-1之间的忠实度分数（1=完全基于上下文，0=完全编造）。
格式：分数: X.XX"""

    response = llm_fn(prompt)
    # Extract score
    import re
    match = re.search(r'分数[:：]\s*([0-9]*\.?[0-9]+)', response)
    if match:
        return min(1.0, max(0.0, float(match.group(1))))
    return 0.5  # Default if parsing fails


def _faithfulness_lexical(answer: str, contexts: List[str]) -> float:
    """Lexical overlap-based faithfulness approximation."""
    # Tokenize answer into keywords
    answer_tokens = set(_simple_tokenize(answer))
    context_tokens = set()
    for ctx in contexts:
        context_tokens.update(_simple_tokenize(ctx))

    if not answer_tokens:
        return 0.0

    # Fraction of answer keywords found in context
    overlap = answer_tokens & context_tokens
    # Penalize very short answers
    coverage = len(overlap) / len(answer_tokens)
    return min(1.0, coverage)


def answer_relevancy(question: str, answer: str,
                     llm_fn: Optional[Callable] = None,
                     embedding_fn: Optional[Callable] = None) -> float:
    """
    Answer Relevancy: measures how relevant the answer is to the question.

    Implementation:
    - If embedding_fn provided: cosine similarity between question and answer embeddings
    - If llm_fn provided: LLM-based relevance judgment
    - Fallback: lexical overlap
    """
    if not question or not answer:
        return 0.0

    if embedding_fn is not None:
        return _relevancy_embedding(question, answer, embedding_fn)
    if llm_fn is not None:
        return _relevancy_llm(question, answer, llm_fn)
    return _relevancy_lexical(question, answer)


def _relevancy_embedding(question: str, answer: str, embedding_fn: Callable) -> float:
    """Embedding cosine similarity based answer relevancy."""
    embeddings = embedding_fn([question, answer])
    q_emb = np.array(embeddings[0])
    a_emb = np.array(embeddings[1])
    # Cosine similarity
    dot = np.dot(q_emb, a_emb)
    norm_q = np.linalg.norm(q_emb)
    norm_a = np.linalg.norm(a_emb)
    if norm_q == 0 or norm_a == 0:
        return 0.0
    return float(dot / (norm_q * norm_a))


def _relevancy_llm(question: str, answer: str, llm_fn: Callable) -> float:
    """LLM-based answer relevancy."""
    prompt = f"""请判断以下回答与问题的相关程度。

问题：{question}
回答：{answer}

请从以下维度评估：
1. 回答是否直接回应了问题
2. 回答是否包含无关内容
3. 回答的完整性

最后输出一个0-1之间的相关度分数（1=完全相关，0=完全不相关）。
格式：分数: X.XX"""

    response = llm_fn(prompt)
    import re
    match = re.search(r'分数[:：]\s*([0-9]*\.?[0-9]+)', response)
    if match:
        return min(1.0, max(0.0, float(match.group(1))))
    return 0.5


def _relevancy_lexical(question: str, answer: str) -> float:
    """Lexical overlap based answer relevancy."""
    q_tokens = set(_simple_tokenize(question))
    a_tokens = set(_simple_tokenize(answer))
    if not q_tokens:
        return 0.0
    overlap = q_tokens & a_tokens
    return len(overlap) / len(q_tokens)


def _simple_tokenize(text: str) -> List[str]:
    """Simple tokenization for fallback metrics."""
    import re
    # Chinese character-level + English word-level
    tokens = re.findall(r'[\u4e00-\u9fff]|[a-zA-Z0-9]+', text.lower())
    # Remove single-character Chinese tokens (too noisy) but keep English words
    return [t for t in tokens if len(t) > 1 or re.match(r'[a-zA-Z0-9]', t)]


# ============================================================================
# Aggregated Evaluation
# ============================================================================

@dataclass
class RetrievalMetrics:
    """Container for retrieval evaluation results."""
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    num_queries: int = 0

    def to_dict(self) -> Dict:
        return {
            "Recall@1": round(self.recall_at_1, 4),
            "Recall@3": round(self.recall_at_3, 4),
            "Recall@5": round(self.recall_at_5, 4),
            "Recall@10": round(self.recall_at_10, 4),
            "MRR": round(self.mrr, 4),
            "NDCG@5": round(self.ndcg_at_5, 4),
            "NDCG@10": round(self.ndcg_at_10, 4),
            "num_queries": self.num_queries,
        }


@dataclass
class GenerationMetrics:
    """Container for generation evaluation results."""
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    num_queries: int = 0

    def to_dict(self) -> Dict:
        return {
            "Faithfulness": round(self.faithfulness, 4),
            "Answer Relevancy": round(self.answer_relevancy, 4),
            "num_queries": self.num_queries,
        }


def evaluate_retrieval(
    all_retrieved_ids: List[List[str]],
    all_relevant_ids: List[List[str]],
    k_values: Optional[List[int]] = None,
) -> RetrievalMetrics:
    """
    Evaluate retrieval across all queries.

    Args:
        all_retrieved_ids: list of retrieved ID lists (one per query)
        all_relevant_ids: list of relevant ID lists (one per query)
        k_values: list of K values for Recall@K

    Returns:
        RetrievalMetrics with averaged scores
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    n = len(all_retrieved_ids)
    if n == 0:
        return RetrievalMetrics()

    recall_scores = {k: [] for k in k_values}
    mrr_scores = []
    ndcg_5_scores = []
    ndcg_10_scores = []

    for retrieved, relevant in zip(all_retrieved_ids, all_relevant_ids):
        for k in k_values:
            recall_scores[k].append(recall_at_k(retrieved, relevant, k))
        mrr_scores.append(mrr(retrieved, relevant))
        ndcg_5_scores.append(ndcg_at_k(retrieved, relevant, k=5))
        ndcg_10_scores.append(ndcg_at_k(retrieved, relevant, k=10))

    return RetrievalMetrics(
        recall_at_1=np.mean(recall_scores.get(1, [0])) if 1 in recall_scores else 0,
        recall_at_3=np.mean(recall_scores.get(3, [0])) if 3 in recall_scores else 0,
        recall_at_5=np.mean(recall_scores.get(5, [0])) if 5 in recall_scores else 0,
        recall_at_10=np.mean(recall_scores.get(10, [0])) if 10 in recall_scores else 0,
        mrr=np.mean(mrr_scores),
        ndcg_at_5=np.mean(ndcg_5_scores),
        ndcg_at_10=np.mean(ndcg_10_scores),
        num_queries=n,
    )


def evaluate_generation(
    questions: List[str],
    answers: List[str],
    contexts_list: List[List[str]],
    llm_fn: Optional[Callable] = None,
    embedding_fn: Optional[Callable] = None,
) -> GenerationMetrics:
    """
    Evaluate generation quality across all queries.

    Args:
        questions: list of questions
        answers: list of generated answers
        contexts_list: list of context lists (one per query)
        llm_fn: optional LLM function for LLM-based metrics
        embedding_fn: optional embedding function for embedding-based relevancy

    Returns:
        GenerationMetrics with averaged scores
    """
    n = len(questions)
    if n == 0:
        return GenerationMetrics()

    faith_scores = []
    relevancy_scores = []

    for q, a, ctxs in zip(questions, answers, contexts_list):
        faith_scores.append(faithfulness(a, ctxs, llm_fn))
        relevancy_scores.append(answer_relevancy(q, a, llm_fn, embedding_fn))

    return GenerationMetrics(
        faithfulness=np.mean(faith_scores),
        answer_relevancy=np.mean(relevancy_scores),
        num_queries=n,
    )
