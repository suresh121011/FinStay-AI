"""Corrective RAG (CRAG) — Self-correcting retrieval pipeline.

CRAG evaluates retrieved documents for relevance and takes corrective
action if documents are insufficient:
1. Retrieve documents
2. Grade each document for relevance
3. If relevant: use them
4. If ambiguous: supplement with web search
5. If irrelevant: rewrite query and retry
"""

import logging
from enum import Enum

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class RelevanceGrade(str, Enum):
    RELEVANT = "relevant"
    AMBIGUOUS = "ambiguous"
    IRRELEVANT = "irrelevant"


def grade_document_relevance(
    query: str, document: Document, llm_chain=None
) -> RelevanceGrade:
    """Grade a document's relevance to the query.

    Uses keyword overlap and metadata signals as a fast heuristic.
    Falls back to LLM grading when available.
    """
    text = document.page_content.lower()
    query_terms = set(query.lower().split())

    # Count query term matches
    matches = sum(1 for term in query_terms if term in text and len(term) > 3)
    match_ratio = matches / max(len(query_terms), 1)

    # Check relevance score from retrieval
    relevance_score = document.metadata.get("relevance_score", 0)
    rerank_score = document.metadata.get("rerank_score", 0)

    # Combined scoring
    if rerank_score > 0.5 or (relevance_score > 0.7 and match_ratio > 0.3):
        return RelevanceGrade.RELEVANT
    elif relevance_score > 0.4 or match_ratio > 0.2:
        return RelevanceGrade.AMBIGUOUS
    else:
        return RelevanceGrade.IRRELEVANT


def corrective_retrieve(
    query: str,
    documents: list[Document],
    retriever_fn=None,
    max_retries: int = 2,
) -> tuple[list[Document], dict]:
    """Apply CRAG pipeline to evaluate and correct retrieval results.

    Returns:
        Tuple of (filtered_documents, metadata_dict)
    """
    metadata = {
        "strategy": "corrective_rag",
        "retries": 0,
        "grades": {"relevant": 0, "ambiguous": 0, "irrelevant": 0},
        "corrective_actions": [],
    }

    # Grade all documents
    graded_docs: list[tuple[Document, RelevanceGrade]] = []
    for doc in documents:
        grade = grade_document_relevance(query, doc)
        doc.metadata["relevance_grade"] = grade.value
        graded_docs.append((doc, grade))
        metadata["grades"][grade.value] += 1

    # Separate by grade
    relevant = [d for d, g in graded_docs if g == RelevanceGrade.RELEVANT]
    ambiguous = [d for d, g in graded_docs if g == RelevanceGrade.AMBIGUOUS]
    irrelevant = [d for d, g in graded_docs if g == RelevanceGrade.IRRELEVANT]

    logger.info(
        f"CRAG grades: {len(relevant)} relevant, "
        f"{len(ambiguous)} ambiguous, {len(irrelevant)} irrelevant"
    )

    # Decision logic
    if len(relevant) >= 2:
        # Good retrieval — use relevant + some ambiguous docs
        result = relevant + ambiguous[:2]
        metadata["corrective_actions"].append("used_relevant_docs")
    elif len(relevant) + len(ambiguous) >= 2:
        # Partial — use what we have
        result = relevant + ambiguous
        metadata["corrective_actions"].append("included_ambiguous_docs")
    elif retriever_fn and metadata["retries"] < max_retries:
        # Poor retrieval — rewrite query and retry
        rewritten = _rewrite_query(query)
        metadata["retries"] += 1
        metadata["corrective_actions"].append(f"query_rewrite: {rewritten}")
        logger.info(f"CRAG rewriting query: '{query}' → '{rewritten}'")

        new_docs = retriever_fn(rewritten)
        # Recursively apply CRAG to new results
        result, sub_meta = corrective_retrieve(
            rewritten, new_docs, retriever_fn, max_retries - 1
        )
        metadata["retries"] += sub_meta["retries"]
        metadata["corrective_actions"].extend(sub_meta["corrective_actions"])
    else:
        # Last resort — use everything we have
        result = relevant + ambiguous + irrelevant[:1]
        metadata["corrective_actions"].append("fallback_all_docs")

    for doc in result:
        doc.metadata["rag_strategy"] = "corrective_rag"

    return result, metadata


def _rewrite_query(query: str) -> str:
    """Rewrite a query to improve retrieval (heuristic-based).

    In production, this would use an LLM to rephrase the query.
    """
    # Simple heuristic: add domain context keywords
    finance_terms = {"revenue", "profit", "investment", "financial", "stock", "market"}
    hotel_terms = {"hotel", "room", "guest", "booking", "amenity", "resort"}

    query_lower = query.lower()
    has_finance = any(t in query_lower for t in finance_terms)
    has_hotel = any(t in query_lower for t in hotel_terms)

    if has_finance and not has_hotel:
        return f"{query} financial analysis report data"
    elif has_hotel and not has_finance:
        return f"{query} hotel hospitality operations guest"
    else:
        return f"{query} detailed analysis information"
