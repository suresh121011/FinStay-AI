"""Hybrid retrieval combining dense and sparse search with reciprocal rank fusion."""

import logging
from collections import defaultdict

from langchain_core.documents import Document

from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_store import BM25Store

import config

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combines dense (vector) and sparse (BM25) retrieval with RRF."""

    def __init__(self, vector_store: VectorStore, bm25_store: BM25Store):
        self.vector_store = vector_store
        self.bm25_store = bm25_store

    def search(
        self,
        query: str,
        domain: str | None = None,
        top_k: int = config.TOP_K,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> list[Document]:
        """Perform hybrid search with Reciprocal Rank Fusion (RRF).

        RRF combines rankings from multiple retrieval methods using:
        score = sum(1 / (k + rank)) for each method
        where k is a constant (default 60) that reduces the impact of high rankings.
        """
        # Fetch from both sources with extra results for better fusion
        fetch_k = top_k * 3

        dense_results = self.vector_store.search(query, domain=domain, top_k=fetch_k)
        sparse_results = self.bm25_store.search(query, domain=domain, top_k=fetch_k)

        # Reciprocal Rank Fusion
        k = 60  # RRF constant
        rrf_scores: dict[str, float] = defaultdict(float)
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(dense_results):
            doc_id = _doc_id(doc)
            rrf_scores[doc_id] += dense_weight * (1.0 / (k + rank + 1))
            doc_map[doc_id] = doc

        for rank, doc in enumerate(sparse_results):
            doc_id = _doc_id(doc)
            rrf_scores[doc_id] += sparse_weight * (1.0 / (k + rank + 1))
            if doc_id not in doc_map:
                doc_map[doc_id] = doc

        # Sort by fused score
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

        results = []
        for doc_id in sorted_ids:
            doc = doc_map[doc_id]
            doc.metadata["rrf_score"] = round(rrf_scores[doc_id], 6)
            doc.metadata["retrieval_method"] = "hybrid"
            results.append(doc)

        logger.info(
            f"Hybrid search: {len(dense_results)} dense + "
            f"{len(sparse_results)} sparse → {len(results)} fused results"
        )
        return results


def _doc_id(doc: Document) -> str:
    """Generate a unique ID for a document based on content hash."""
    return str(hash(doc.page_content[:200]))
