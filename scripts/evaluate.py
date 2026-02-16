"""Evaluation script — Test the RAG pipeline with sample queries."""

import sys
import logging
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_store import BM25Store
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import rerank
from src.rag.adaptive_rag import classify_query
from src.evaluation.evaluator import evaluate_response, batch_evaluate
from src.ingestion.loader import load_all_domains
from src.ingestion.chunker import chunk_documents
from src.ingestion.preprocessor import preprocess_documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Test queries covering different domains and complexities
TEST_QUERIES = [
    # Finance - Simple
    {"query": "What is Marriott's total revenue?", "domain": "finance"},
    {"query": "What is RevPAR?", "domain": "finance"},
    # Finance - Moderate
    {"query": "Compare Marriott and Hilton financial performance", "domain": "finance"},
    {"query": "What are the key risk factors for hotel companies?", "domain": "finance"},
    # Hotel - Simple
    {"query": "What is the check-in time at Grand Horizon Hotel?", "domain": "hotel"},
    {"query": "What are the dining options at Coastal Breeze Resort?", "domain": "hotel"},
    # Hotel - Moderate
    {"query": "What do guests say about the spa at Grand Horizon?", "domain": "hotel"},
    {"query": "Is Coastal Breeze Resort suitable for families?", "domain": "hotel"},
    # Cross-Domain
    {"query": "What is the ROI of hotel spa investments?", "domain": "cross_domain"},
    {"query": "How do guest reviews impact hotel financial performance?", "domain": "cross_domain"},
]


def main():
    logger.info("=" * 60)
    logger.info("FinStay AI — Evaluation Pipeline")
    logger.info("=" * 60)

    # Initialize stores
    vector_store = VectorStore()
    bm25_store = BM25Store()

    # Check if data exists
    stats = vector_store.get_stats()
    if sum(stats.values()) == 0:
        logger.info("No data found. Running ingestion first...")
        all_docs = load_all_domains(config.DATA_DIR)
        for domain, docs in all_docs.items():
            docs = preprocess_documents(docs)
            chunks = chunk_documents(docs)
            vector_store.add_documents(chunks, domain)
            bm25_store.add_documents(chunks, domain)
    else:
        # Rebuild BM25 (in-memory)
        all_docs = load_all_domains(config.DATA_DIR)
        for domain, docs in all_docs.items():
            docs = preprocess_documents(docs)
            chunks = chunk_documents(docs)
            bm25_store.add_documents(chunks, domain)

    hybrid = HybridRetriever(vector_store, bm25_store)

    # Evaluate each query
    results = []
    for i, test in enumerate(TEST_QUERIES, 1):
        query = test["query"]
        expected_domain = test["domain"]

        logger.info(f"\n[{i}/{len(TEST_QUERIES)}] Query: {query}")

        # Classify
        classification = classify_query(query)
        logger.info(f"  Domain: {classification['domain']} (expected: {expected_domain})")
        logger.info(f"  Strategy: {classification['strategy'].value}")

        # Retrieve
        docs = hybrid.search(query, top_k=5)
        logger.info(f"  Retrieved: {len(docs)} documents")

        # Rerank
        if docs:
            docs = rerank(query, docs, top_k=3)
            logger.info(f"  Reranked: {len(docs)} documents")

        # Create a context-based answer (no LLM for offline eval)
        if docs:
            answer = f"Based on retrieved documents: {docs[0].page_content[:300]}"
        else:
            answer = "No relevant documents found."

        # Evaluate
        metrics = evaluate_response(query, answer, docs)
        logger.info(f"  Metrics: {metrics}")

        results.append({
            "query": query,
            "answer": answer,
            "documents": docs,
            "domain_correct": classification["domain"] == expected_domain
                or (classification["domain"] == "general" and expected_domain in ("finance", "hotel")),
            "metrics": metrics,
        })

    # Aggregate results
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 60)

    # Domain classification accuracy
    domain_correct = sum(1 for r in results if r["domain_correct"])
    logger.info(f"Domain Classification Accuracy: {domain_correct}/{len(results)} "
                f"({domain_correct/len(results):.0%})")

    # Aggregate metrics
    agg = batch_evaluate(results)
    logger.info(f"Average Metrics:")
    for metric, value in agg.items():
        logger.info(f"  {metric}: {value:.1%}")

    # Save results
    output_path = config.ROOT_DIR / "evaluation_results.json"
    serializable = []
    for r in results:
        serializable.append({
            "query": r["query"],
            "domain_correct": r["domain_correct"],
            "metrics": r["metrics"],
        })

    output_path.write_text(json.dumps(serializable, indent=2))
    logger.info(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
