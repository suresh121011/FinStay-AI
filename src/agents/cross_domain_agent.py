"""Cross-Domain Agent — Connects Finance and Hotel industry insights."""

import logging

import config

logger = logging.getLogger(__name__)


def get_cross_domain_prompt(query: str, context: str) -> str:
    """Build a cross-domain analysis prompt."""
    return f"""{config.CROSS_DOMAIN_PROMPT}

CONTEXT FROM FINANCE AND HOTEL DOCUMENTS:
{context}

USER QUESTION: {query}

Provide a comprehensive cross-domain analysis. Include:
1. Financial perspective on the hotel/hospitality aspect
2. Hospitality perspective on the financial aspect
3. Connections and insights across both domains
4. Data-backed conclusions with source citations
5. Actionable recommendations if applicable

CROSS-DOMAIN ANALYSIS:"""


def format_cross_domain_data(documents: list) -> str:
    """Format cross-domain documents grouped by source domain."""
    finance_docs = []
    hotel_docs = []
    cross_docs = []

    for doc in documents:
        domain = doc.metadata.get("domain", "unknown")
        if domain == "finance":
            finance_docs.append(doc)
        elif domain == "hotel":
            hotel_docs.append(doc)
        else:
            cross_docs.append(doc)

    parts = []

    if finance_docs:
        parts.append("=== FINANCIAL CONTEXT ===")
        for i, doc in enumerate(finance_docs, 1):
            source = doc.metadata.get("filename", "unknown")
            parts.append(f"[Finance {i}] {source}\n{doc.page_content}")

    if hotel_docs:
        parts.append("\n=== HOSPITALITY CONTEXT ===")
        for i, doc in enumerate(hotel_docs, 1):
            source = doc.metadata.get("filename", "unknown")
            parts.append(f"[Hotel {i}] {source}\n{doc.page_content}")

    if cross_docs:
        parts.append("\n=== CROSS-DOMAIN CONTEXT ===")
        for i, doc in enumerate(cross_docs, 1):
            source = doc.metadata.get("filename", "unknown")
            parts.append(f"[Cross {i}] {source}\n{doc.page_content}")

    return "\n\n".join(parts)
