"""
Unit tests for core modules.
Run: python -m pytest tests/ -v
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np

from src.chunking import FixedSizeChunker, SentenceChunker, get_chunker, Chunk
from src.retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from src.evaluation import recall_at_k, mrr, ndcg_at_k, evaluate_retrieval


class TestChunking(unittest.TestCase):
    def test_fixed_size_chunker(self):
        chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
        text = "这是一段测试文本。" * 50
        chunks = chunker.split(text, "test_doc")
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertIsInstance(c, Chunk)
            self.assertTrue(c.text.strip())

    def test_sentence_chunker(self):
        chunker = SentenceChunker(chunk_size=2, chunk_overlap=1)
        text = "第一句。第二句。第三句。第四句。第五句。"
        chunks = chunker.split(text, "test")
        self.assertGreater(len(chunks), 1)

    def test_chunker_factory(self):
        chunker = get_chunker("fixed_size", chunk_size=128)
        self.assertIsInstance(chunker, FixedSizeChunker)

    def test_unknown_chunker_raises(self):
        with self.assertRaises(ValueError):
            get_chunker("nonexistent")


class TestBM25Retriever(unittest.TestCase):
    def setUp(self):
        self.retriever = BM25Retriever(language="zh")
        self.texts = [
            "维生素C可以预防感冒，增强免疫力。",
            "益生菌有助于肠道健康，改善消化。",
            "褪黑素可以调节睡眠，改善失眠。",
        ]
        self.ids = ["doc_0", "doc_1", "doc_2"]
        self.retriever.index(self.texts, self.ids)

    def test_index(self):
        self.assertEqual(self.retriever.corpus_size, 3)

    def test_retrieve(self):
        results = self.retriever.retrieve("维生素C感冒", top_k=2)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0][0], "doc_0")

    def test_retrieve_with_text(self):
        results = self.retriever.retrieve_with_text("益生菌", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "doc_1")


class TestDenseRetriever(unittest.TestCase):
    def setUp(self):
        # Simple embedding: count of each character
        def dummy_embed(texts):
            return np.array([[len(t), sum(ord(c) for c in t) % 100] for t in texts], dtype=np.float32)
        self.retriever = DenseRetriever(embedding_fn=dummy_embed, use_faiss=False)
        self.texts = ["苹果香蕉", "维生素C", "益生菌肠道"]
        self.ids = ["d0", "d1", "d2"]
        self.retriever.index(self.texts, self.ids)

    def test_retrieve(self):
        results = self.retriever.retrieve("维生素", top_k=2)
        self.assertEqual(len(results), 2)


class TestHybridRetriever(unittest.TestCase):
    def setUp(self):
        def dummy_embed(texts):
            return np.array([[len(t), sum(ord(c) for c in t) % 100] for t in texts], dtype=np.float32)
        self.bm25 = BM25Retriever(language="zh")
        self.dense = DenseRetriever(embedding_fn=dummy_embed, use_faiss=False)
        texts = ["维生素C感冒", "益生菌肠道", "褪黑素睡眠"]
        ids = ["d0", "d1", "d2"]
        self.bm25.index(texts, ids)
        self.dense.index(texts, ids)
        self.hybrid = HybridRetriever(self.bm25, self.dense, fusion_method="rrf")

    def test_retrieve(self):
        results = self.hybrid.retrieve("维生素", top_k=2)
        self.assertEqual(len(results), 2)


class TestMetrics(unittest.TestCase):
    def test_recall_at_k(self):
        retrieved = ["a", "b", "c", "d"]
        relevant = ["a", "c"]
        self.assertEqual(recall_at_k(retrieved, relevant, k=2), 0.5)
        self.assertEqual(recall_at_k(retrieved, relevant, k=4), 1.0)

    def test_mrr(self):
        retrieved = ["x", "a", "b"]
        relevant = ["a", "b"]
        self.assertAlmostEqual(mrr(retrieved, relevant), 0.5)

    def test_mrr_no_relevant(self):
        self.assertEqual(mrr(["x", "y"], ["z"]), 0.0)

    def test_ndcg_at_k(self):
        retrieved = ["a", "b", "c"]
        relevant = ["a", "c"]
        score = ndcg_at_k(retrieved, relevant, k=3)
        self.assertGreater(score, 0)
        self.assertLessEqual(score, 1.0)

    def test_evaluate_retrieval(self):
        all_retrieved = [["a", "b", "c"], ["x", "y", "z"]]
        all_relevant = [["a"], ["z"]]
        metrics = evaluate_retrieval(all_retrieved, all_relevant, k_values=[1, 3])
        self.assertEqual(metrics.num_queries, 2)
        self.assertGreater(metrics.recall_at_3, 0)


if __name__ == "__main__":
    unittest.main()
