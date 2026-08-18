"""
Quick demo: show how to use the RAG pipeline with a sample query.
Run: python demo.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import RAGPipeline, PipelineConfig
from src.data_generator import generate_dataset, load_dataset


def main():
    print("=" * 60)
    print("Adaptive RAG - Quick Demo")
    print("=" * 60)

    # Load or generate dataset
    dataset_path = "data/processed/ecommerce_health_qa.json"
    if not os.path.exists(dataset_path):
        dataset = generate_dataset()
    else:
        dataset = load_dataset(dataset_path)

    documents = [(d["doc_id"], d["content"]) for d in dataset["documents"]]
    print(f"\nLoaded {len(documents)} documents")

    # Configure pipeline: Hybrid + Reranker
    config = PipelineConfig(
        chunker_name="fixed_size",
        chunker_kwargs={"chunk_size": 256, "chunk_overlap": 50},
        use_bm25=True,
        use_dense=True,
        use_reranker=True,
        use_query_rewrite=False,
        top_k=20,
        reranker_top_n=5,
    )

    pipeline = RAGPipeline(config)
    pipeline.index_documents(documents)
    print(f"Indexed into {pipeline.num_chunks} chunks")
    print(f"Components: {pipeline.component_summary}")

    # Sample queries
    sample_queries = [
        "维生素C每天应该吃多少？",
        "益生菌怎么选？",
        "失眠吃什么补充剂？",
        "乳清蛋白什么时候喝最好？",
    ]

    print("\n" + "=" * 60)
    print("Sample Queries & Results")
    print("=" * 60)

    for query in sample_queries:
        result = pipeline.query(query)
        print(f"\nQuery: {query}")
        print(f"  Top-{len(result['retrieved_ids'])} results:")
        for i, (cid, text, score) in enumerate(
            zip(result["retrieved_ids"], result["retrieved_texts"], result["retrieved_scores"]), 1
        ):
            doc_id = cid.rsplit("_chunk_", 1)[0] if "_chunk_" in cid else cid
            preview = text[:60].replace("\n", " ")
            print(f"  {i}. [{doc_id}] score={score:.4f} | {preview}...")

    print("\n" + "=" * 60)
    print("Demo complete! Run 'python run_experiments.py' for full ablation.")
    print("=" * 60)


if __name__ == "__main__":
    main()
