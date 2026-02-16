"""Finance Domain Agent — Specialized in financial document analysis."""

import logging

import config

logger = logging.getLogger(__name__)


def get_finance_prompt(query: str, context: str) -> str:
    """Build a finance-specialized prompt."""
    return f"""{config.FINANCE_AGENT_PROMPT}

CONTEXT FROM FINANCIAL DOCUMENTS:
{context}

USER QUESTION: {query}

Provide a detailed, well-structured answer. Include:
1. Direct answer to the question
2. Supporting data/numbers from the documents
3. Industry context where relevant
4. Source citations

ANSWER:"""


def format_financial_data(documents: list) -> str:
    """Format financial documents with domain-specific structure."""
    parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("filename", "unknown")
        category = doc.metadata.get("category", "general")
        metrics = doc.metadata.get("financial_metrics", [])

        header = f"[Document {i}] Source: {source} | Category: {category}"
        if metrics:
            if isinstance(metrics, str):
                header += f" | Metrics: {metrics}"
            else:
                header += f" | Metrics: {', '.join(metrics[:5])}"

        parts.append(f"{header}\n{doc.page_content}")

    return "\n\n---\n\n".join(parts)
