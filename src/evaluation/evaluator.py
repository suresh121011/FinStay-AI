"""RAG evaluation using custom metrics (RAGAS-inspired)."""

import re
import logging
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def evaluate_response(
    query: str,
    answer: str,
    documents: list[Document],
    ground_truth: str | None = None,
) -> dict[str, float]:
    """Evaluate a RAG response across multiple dimensions.

    Metrics (0.0 to 1.0):
    - context_relevance: How relevant are the retrieved documents to the query
    - answer_relevance: How relevant is the answer to the query
    - faithfulness: How well is the answer grounded in the documents
    - completeness: How complete is the answer
    """
    metrics = {
        "context_relevance": _context_relevance(query, documents),
        "answer_relevance": _answer_relevance(query, answer),
        "faithfulness": _faithfulness(answer, documents),
        "completeness": _completeness(query, answer),
    }

    # Overall score (weighted average)
    weights = {
        "context_relevance": 0.2,
        "answer_relevance": 0.3,
        "faithfulness": 0.3,
        "completeness": 0.2,
    }
    metrics["overall"] = round(
        sum(metrics[k] * weights[k] for k in weights), 3
    )

    return metrics


def _context_relevance(query: str, documents: list[Document]) -> float:
    """Measure how relevant retrieved documents are to the query."""
    if not documents:
        return 0.0

    query_terms = set(
        t.lower() for t in query.split() if len(t) > 3
    )
    if not query_terms:
        return 0.5

    relevance_scores = []
    for doc in documents:
        doc_lower = doc.page_content.lower()
        matches = sum(1 for t in query_terms if t in doc_lower)
        score = matches / len(query_terms)
        relevance_scores.append(min(score * 1.5, 1.0))  # Scale up slightly

    return round(sum(relevance_scores) / len(relevance_scores), 3)


def _answer_relevance(query: str, answer: str) -> float:
    """Measure how relevant the answer is to the query."""
    if not answer or len(answer) < 10:
        return 0.0

    query_terms = set(
        t.lower() for t in query.split() if len(t) > 3
    )
    answer_lower = answer.lower()

    if not query_terms:
        return 0.5

    matches = sum(1 for t in query_terms if t in answer_lower)
    base_score = matches / len(query_terms)

    # Bonus for structured answers
    structure_bonus = 0
    if any(marker in answer for marker in ["\n1.", "\n-", "\n*", "##"]):
        structure_bonus = 0.1

    return round(min(base_score + structure_bonus, 1.0), 3)


def _faithfulness(answer: str, documents: list[Document]) -> float:
    """Measure how well the answer is grounded in source documents."""
    if not documents or not answer:
        return 0.0

    doc_text = " ".join(d.page_content.lower() for d in documents)
    sentences = [s.strip() for s in re.split(r'[.!?]+', answer) if len(s.strip()) > 15]

    if not sentences:
        return 0.5

    grounded = 0
    for sentence in sentences:
        terms = [t.lower() for t in sentence.split() if len(t) > 4]
        if not terms:
            grounded += 1
            continue
        matches = sum(1 for t in terms if t in doc_text)
        if matches / len(terms) >= 0.25:
            grounded += 1

    return round(grounded / len(sentences), 3)


def _completeness(query: str, answer: str) -> float:
    """Measure how complete the answer is."""
    if not answer:
        return 0.0

    score = 0.0

    # Length-based (reasonable answers are 100-2000 chars)
    length = len(answer)
    if length < 50:
        score += 0.1
    elif length < 200:
        score += 0.4
    elif length < 500:
        score += 0.7
    elif length < 2000:
        score += 1.0
    else:
        score += 0.8  # Slightly penalize very long answers

    # Check for multi-part queries
    question_words = ["what", "how", "why", "when", "where", "which", "who"]
    q_count = sum(1 for w in query.lower().split() if w in question_words)
    if q_count > 1:
        # Multi-part question — check if answer seems to address multiple aspects
        paragraph_count = answer.count("\n\n") + 1
        if paragraph_count >= q_count:
            score = min(score + 0.1, 1.0)

    return round(score, 3)


def batch_evaluate(
    qa_pairs: list[dict[str, Any]],
) -> dict[str, float]:
    """Evaluate a batch of QA pairs and return aggregate metrics."""
    all_metrics: dict[str, list[float]] = {
        "context_relevance": [],
        "answer_relevance": [],
        "faithfulness": [],
        "completeness": [],
        "overall": [],
    }

    for pair in qa_pairs:
        metrics = evaluate_response(
            query=pair["query"],
            answer=pair["answer"],
            documents=pair.get("documents", []),
            ground_truth=pair.get("ground_truth"),
        )
        for k, v in metrics.items():
            all_metrics[k].append(v)

    # Aggregate
    return {
        k: round(sum(v) / max(len(v), 1), 3)
        for k, v in all_metrics.items()
    }
