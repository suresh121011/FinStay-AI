"""Cross-encoder reranking for improved result quality."""

import logging

from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

import config

logger = logging.getLogger(__name__)

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    """Lazy-load the cross-encoder reranker model."""
    global _reranker
    if _reranker is None:
        logger.info("Loading cross-encoder reranker model...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        logger.info("Reranker model loaded")
    return _reranker


def rerank(
    query: str,
    documents: list[Document],
    top_k: int = config.RERANK_TOP_K,
) -> list[Document]:
    """Rerank documents using a cross-encoder model.

    Cross-encoders are more accurate than bi-encoders because they
    jointly encode the query and document, but are slower.
    Use after initial retrieval to refine top results.
    """
    if not documents:
        return []

    reranker = get_reranker()

    # Create query-document pairs
    pairs = [(query, doc.page_content) for doc in documents]

    # Score all pairs
    scores = reranker.predict(pairs)

    # Attach scores and sort
    scored_docs = list(zip(documents, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    results = []
    for doc, score in scored_docs[:top_k]:
        doc.metadata["rerank_score"] = round(float(score), 4)
        doc.metadata["reranked"] = True
        results.append(doc)

    logger.info(
        f"Reranked {len(documents)} docs → top {len(results)} "
        f"(scores: {results[0].metadata['rerank_score']:.3f} to "
        f"{results[-1].metadata['rerank_score']:.3f})"
    )
    return results
