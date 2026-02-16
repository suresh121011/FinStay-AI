"""Adaptive RAG — Intelligent strategy selection based on query analysis.

Adaptive RAG analyzes the incoming query and selects the optimal
retrieval and generation strategy:
1. Simple factual → Direct retrieval + answer
2. Complex analytical → Multi-step decomposition + synthesis
3. Ambiguous/vague → Corrective RAG with query refinement
4. Cross-domain → Multi-source retrieval + cross-domain synthesis
"""

import re
import logging
from enum import Enum

from langchain_core.documents import Document

import config

logger = logging.getLogger(__name__)


class QueryComplexity(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    CROSS_DOMAIN = "cross_domain"


class RAGStrategy(str, Enum):
    DIRECT = "direct"              # Simple retrieval + answer
    CORRECTIVE = "corrective"      # CRAG with document grading
    SELF_RAG = "self_rag"         # Self-reflective generation
    DECOMPOSED = "decomposed"      # Multi-step query decomposition
    GRAPH_ENHANCED = "graph"       # Knowledge graph + retrieval
    FULL_PIPELINE = "full"         # All techniques combined


def classify_query(query: str) -> dict:
    """Analyze a query to determine optimal RAG strategy.

    Returns classification with domain, complexity, and recommended strategy.
    """
    query_lower = query.lower()
    result = {
        "query": query,
        "domain": _detect_domain(query_lower),
        "complexity": _assess_complexity(query_lower),
        "strategy": RAGStrategy.DIRECT,
        "sub_queries": [],
        "reasoning": "",
    }

    # Strategy selection logic
    complexity = result["complexity"]
    domain = result["domain"]

    if domain == "cross_domain":
        result["strategy"] = RAGStrategy.FULL_PIPELINE
        result["reasoning"] = "Cross-domain query requires multi-source retrieval"
        result["sub_queries"] = _decompose_query(query, domain)
    elif complexity == QueryComplexity.COMPLEX:
        result["strategy"] = RAGStrategy.DECOMPOSED
        result["reasoning"] = "Complex query requires multi-step decomposition"
        result["sub_queries"] = _decompose_query(query, domain)
    elif complexity == QueryComplexity.MODERATE:
        result["strategy"] = RAGStrategy.SELF_RAG
        result["reasoning"] = "Moderate query benefits from self-reflective generation"
    elif _is_vague(query_lower):
        result["strategy"] = RAGStrategy.CORRECTIVE
        result["reasoning"] = "Vague query requires corrective retrieval"
    else:
        result["strategy"] = RAGStrategy.DIRECT
        result["reasoning"] = "Simple factual query — direct retrieval sufficient"

    logger.info(
        f"Query classified: domain={domain}, complexity={complexity}, "
        f"strategy={result['strategy']}"
    )
    return result


def _detect_domain(query: str) -> str:
    """Detect which domain(s) a query belongs to."""
    finance_score = sum(
        1 for kw in config.FINANCE_KEYWORDS if kw.lower() in query
    )
    hotel_score = sum(
        1 for kw in config.HOTEL_KEYWORDS if kw.lower() in query
    )

    if finance_score > 0 and hotel_score > 0:
        return "cross_domain"
    elif finance_score > hotel_score:
        return "finance"
    elif hotel_score > finance_score:
        return "hotel"
    else:
        return "general"


def _assess_complexity(query: str) -> QueryComplexity:
    """Assess query complexity based on linguistic features."""
    # Indicators of complex queries
    complex_indicators = [
        r'\b(?:compare|contrast|analyze|evaluate|assess)\b',
        r'\b(?:how does .+ affect|what is the impact|relationship between)\b',
        r'\b(?:pros and cons|advantages and disadvantages)\b',
        r'\b(?:trend|over time|historically|forecast)\b',
        r'\b(?:why|explain why|reason for)\b',
    ]

    # Indicators of moderate queries
    moderate_indicators = [
        r'\b(?:what is|what are|how much|how many)\b',
        r'\b(?:describe|list|summarize)\b',
        r'\b(?:difference between)\b',
    ]

    complex_matches = sum(
        1 for pattern in complex_indicators if re.search(pattern, query)
    )
    moderate_matches = sum(
        1 for pattern in moderate_indicators if re.search(pattern, query)
    )

    # Also factor in query length
    word_count = len(query.split())

    if complex_matches >= 1 or word_count > 25:
        return QueryComplexity.COMPLEX
    elif moderate_matches >= 1 or word_count > 12:
        return QueryComplexity.MODERATE
    else:
        return QueryComplexity.SIMPLE


def _is_vague(query: str) -> bool:
    """Check if a query is too vague for direct retrieval."""
    word_count = len(query.split())
    if word_count < 3:
        return True
    vague_patterns = [
        r'^(?:tell me about|what about|info on)\b',
        r'^(?:help|anything)\b',
    ]
    return any(re.search(p, query) for p in vague_patterns)


def _decompose_query(query: str, domain: str) -> list[str]:
    """Decompose a complex query into simpler sub-queries.

    This is a heuristic decomposition. In production, an LLM would do this.
    """
    sub_queries = [query]  # Always include original

    if domain == "cross_domain":
        # Create domain-specific variants
        sub_queries.append(f"{query} financial perspective revenue profit")
        sub_queries.append(f"{query} hotel hospitality operations guest experience")
    elif "compare" in query.lower():
        # Extract comparison subjects and create per-subject queries
        sub_queries.append(f"{query} metrics data statistics")
    elif "trend" in query.lower() or "over time" in query.lower():
        sub_queries.append(f"{query} historical data year-over-year")
        sub_queries.append(f"{query} forecast projection outlook")
    elif "impact" in query.lower() or "affect" in query.lower():
        sub_queries.append(f"{query} cause effect relationship")
        sub_queries.append(f"{query} data evidence statistics")

    return sub_queries[:3]  # Max 3 sub-queries
