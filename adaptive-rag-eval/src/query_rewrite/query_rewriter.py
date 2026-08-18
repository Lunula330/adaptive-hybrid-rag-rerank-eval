"""
Query Rewrite module.

Three strategies:
1. RuleBasedRewriter - synonym expansion, query decomposition, typo correction
2. LLMQueryRewriter - LLM-based query reformulation
3. HyDERewriter - Hypothetical Document Embeddings (generate hypothetical answer, embed it)
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import List, Optional, Callable, Dict


class QueryRewriter(ABC):
    """Abstract base class for query rewriters."""

    name: str = "base"

    @abstractmethod
    def rewrite(self, query: str) -> List[str]:
        """
        Rewrite a query into one or more expanded queries.
        Returns list of rewritten queries (including original if desired).
        """
        ...


class RuleBasedRewriter(QueryRewriter):
    """
    Rule-based query rewrite:
    - Synonym expansion (configurable synonym dictionary)
    - Stopword removal
    - Query decomposition for compound questions
    - Abbreviation expansion
    """

    name = "rule_based"

    # Default synonym map (can be extended)
    DEFAULT_SYNONYMS: Dict[str, List[str]] = {
        "怎么": ["如何", "怎样"],
        "如何": ["怎么", "怎样"],
        "什么": ["哪些", "啥"],
        "好的": ["不错", "优秀"],
        "推荐": ["建议", "推选"],
        "区别": ["差异", "不同"],
        "原因": ["为什么", "为何"],
        "help": ["assist", "support"],
        "good": ["great", "excellent", "nice"],
        "bad": ["poor", "terrible"],
        "buy": ["purchase", "get"],
        "use": ["utilize", "apply"],
    }

    # Common stopwords (Chinese + English)
    STOPWORDS = set([
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
        "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有",
        "看", "好", "自己", "这", "the", "a", "an", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "can", "shall",
    ])

    def __init__(self, synonyms: Optional[Dict[str, List[str]]] = None,
                 remove_stopwords: bool = True,
                 expand_synonyms: bool = True,
                 decompose_compound: bool = True):
        self.synonyms = synonyms or self.DEFAULT_SYNONYMS
        self.remove_stopwords = remove_stopwords
        self.expand_synonyms = expand_synonyms
        self.decompose_compound = decompose_compound

    def rewrite(self, query: str) -> List[str]:
        """Generate rewritten queries using rule-based methods."""
        rewrites = [query]  # Always include original

        # 1. Stopword removal
        if self.remove_stopwords:
            cleaned = self._remove_stopwords(query)
            if cleaned != query and cleaned.strip():
                rewrites.append(cleaned)

        # 2. Synonym expansion
        if self.expand_synonyms:
            expanded = self._expand_synonyms(query)
            if expanded and expanded not in rewrites:
                rewrites.append(expanded)

        # 3. Compound query decomposition
        if self.decompose_compound:
            sub_queries = self._decompose(query)
            for sq in sub_queries:
                if sq not in rewrites:
                    rewrites.append(sq)

        return list(dict.fromkeys(rewrites))  # Deduplicate preserving order

    def _remove_stopwords(self, query: str) -> str:
        """Remove common stopwords from query."""
        words = query.split()
        filtered = [w for w in words if w.lower() not in self.STOPWORDS]
        return " ".join(filtered) if filtered else query

    def _expand_synonyms(self, query: str) -> str:
        """Replace words with their synonyms (first synonym only)."""
        result = query
        for word, syns in self.synonyms.items():
            if word in result and syns:
                result = result.replace(word, syns[0], 1)
        return result if result != query else ""

    def _decompose(self, query: str) -> List[str]:
        """Decompose compound queries connected by conjunctions."""
        sub_queries = []
        # Split by common Chinese/English conjunction patterns
        patterns = [
            r'[，,]', r'和', r'与', r'及', r'以及',
            r' and ', r' or ', r' plus ',
        ]
        parts = [query]
        for pattern in patterns:
            new_parts = []
            for part in parts:
                new_parts.extend(re.split(pattern, part, flags=re.IGNORECASE))
            parts = new_parts

        for part in parts:
            part = part.strip()
            if len(part) > 3 and part != query:
                sub_queries.append(part)
        return sub_queries


class LLMQueryRewriter(QueryRewriter):
    """
    LLM-based query reformulation.
    Uses an LLM to rewrite the query for better retrieval.

    Rewrite types:
    - "general": general query refinement
    - "step_back": step-back prompting (abstract to higher-level concept)
    - "multi_query": generate multiple diverse queries
    """

    name = "llm"

    GENERAL_PROMPT = """请将以下用户问题改写为更适合搜索引擎检索的查询，保持原意但更简洁明确：
用户问题：{query}
改写后的查询："""

    STEP_BACK_PROMPT = """你是一个检索查询优化专家。请针对以下问题，先抽象出更高层次的概念或原理，再生成一个更泛化的检索查询：
用户问题：{query}
抽象概念：
优化后的查询："""

    MULTI_QUERY_PROMPT = """请针对以下用户问题，生成3个不同角度的检索查询，覆盖不同的关键词和表达方式：
用户问题：{query}
查询1：
查询2：
查询3："""

    def __init__(self, llm_fn: Callable[[str], str],
                 rewrite_type: str = "general",
                 num_rewrites: int = 1):
        self.llm_fn = llm_fn
        self.rewrite_type = rewrite_type
        self.num_rewrites = num_rewrites

    def rewrite(self, query: str) -> List[str]:
        """Rewrite query using LLM."""
        if self.rewrite_type == "general":
            prompt = self.GENERAL_PROMPT.format(query=query)
            response = self.llm_fn(prompt)
            rewritten = self._parse_response(response)
            return [query] + ([rewritten] if rewritten else [])
        elif self.rewrite_type == "step_back":
            prompt = self.STEP_BACK_PROMPT.format(query=query)
            response = self.llm_fn(prompt)
            # Extract the last line as the optimized query
            lines = [l.strip() for l in response.strip().split("\n") if l.strip()]
            optimized = lines[-1] if lines else query
            return [query, optimized] if optimized != query else [query]
        elif self.rewrite_type == "multi_query":
            prompt = self.MULTI_QUERY_PROMPT.format(query=query)
            response = self.llm_fn(prompt)
            queries = self._parse_multi_queries(response)
            return [query] + queries
        else:
            return [query]

    def _parse_response(self, response: str) -> str:
        """Extract rewritten query from LLM response."""
        response = response.strip()
        # Remove any prefix like "改写后的查询："
        for prefix in ["改写后的查询：", "改写后：", "查询：", "Optimized:", "Answer:"]:
            if prefix in response:
                response = response.split(prefix)[-1].strip()
        # Take first line
        return response.split("\n")[0].strip()

    def _parse_multi_queries(self, response: str) -> List[str]:
        """Parse multiple queries from LLM response."""
        queries = []
        for line in response.strip().split("\n"):
            line = line.strip()
            # Remove numbering like "1. ", "查询1："
            line = re.sub(r'^\d+[\.\、]\s*', '', line)
            line = re.sub(r'^查询\d+[：:]\s*', '', line)
            if line and len(line) > 3:
                queries.append(line)
        return queries[:self.num_rewrites]


class HyDERewriter(QueryRewriter):
    """
    HyDE (Hypothetical Document Embeddings) query rewrite.
    Generates a hypothetical answer document for the query,
    which is then used for retrieval instead of the query itself.

    Reference: Gao et al., "Precise Zero-Shot Dense Retrieval without Relevance Labels" (2022)
    """

    name = "hyde"

    HYDE_PROMPT = """请针对以下问题，写一段假设性的回答文档（不需要完全准确，但要包含相关的专业术语和知识点），长度约100-200字：
问题：{query}
假设性回答："""

    def __init__(self, llm_fn: Callable[[str], str]):
        self.llm_fn = llm_fn

    def rewrite(self, query: str) -> List[str]:
        """Generate hypothetical document for HyDE."""
        prompt = self.HYDE_PROMPT.format(query=query)
        hypothetical_doc = self.llm_fn(prompt).strip()
        # Return both original query and hypothetical doc for retrieval
        return [query, hypothetical_doc] if hypothetical_doc else [query]
