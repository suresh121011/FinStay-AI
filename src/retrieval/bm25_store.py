"""BM25 sparse retrieval for keyword matching."""

import logging
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

import config

logger = logging.getLogger(__name__)


class BM25Store:
    """BM25-based sparse retrieval store."""

    def __init__(self):
        self._indices: dict[str, BM25Okapi] = {}
        self._documents: dict[str, list[Document]] = {}

    def add_documents(self, documents: list[Document], domain: str) -> None:
        """Index documents for BM25 retrieval."""
        if not documents:
            return

        tokenized_corpus = [
            doc.page_content.lower().split() for doc in documents
        ]

        self._indices[domain] = BM25Okapi(tokenized_corpus)
        self._documents[domain] = documents

        logger.info(f"BM25 indexed {len(documents)} documents for '{domain}'")

    def search(
        self,
        query: str,
        domain: str | None = None,
        top_k: int = config.TOP_K,
    ) -> list[Document]:
        """Search using BM25 keyword matching."""
        tokenized_query = query.lower().split()
        results: list[Document] = []

        domains = [domain] if domain else list(self._indices.keys())

        for d in domains:
            if d not in self._indices:
                continue

            bm25 = self._indices[d]
            docs = self._documents[d]
            scores = bm25.get_scores(tokenized_query)

            # Get top-k indices
            scored_docs = sorted(
                enumerate(scores), key=lambda x: x[1], reverse=True
            )[:top_k]

            for idx, score in scored_docs:
                if score > 0:
                    doc = docs[idx]
                    meta = doc.metadata.copy()
                    meta["bm25_score"] = round(float(score), 4)
                    meta["retrieval_method"] = "sparse"
                    results.append(Document(
                        page_content=doc.page_content,
                        metadata=meta,
                    ))

        results.sort(key=lambda x: x.metadata.get("bm25_score", 0), reverse=True)
        return results[:top_k]

    def get_stats(self) -> dict[str, int]:
        """Return document counts per domain."""
        return {d: len(docs) for d, docs in self._documents.items()}
