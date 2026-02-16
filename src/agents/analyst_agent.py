"""Analyst Agent — Deep analysis with multi-step reasoning."""

import logging

import config

logger = logging.getLogger(__name__)


def get_analyst_prompt(query: str, context: str, sub_queries: list[str] | None = None) -> str:
    """Build an analyst prompt for complex queries."""
    sub_query_section = ""
    if sub_queries:
        sub_query_section = (
            "\n\nDECOMPOSED SUB-QUESTIONS:\n"
            + "\n".join(f"  {i+1}. {sq}" for i, sq in enumerate(sub_queries))
            + "\n\nAddress each sub-question systematically."
        )

    return f"""{config.ANALYST_AGENT_PROMPT}

CONTEXT DOCUMENTS:
{context}
{sub_query_section}

MAIN QUESTION: {query}

Provide a thorough analysis. Structure your response as:

1. EXECUTIVE SUMMARY
   Brief overview of findings (2-3 sentences)

2. DETAILED ANALYSIS
   Address each aspect of the question with supporting evidence

3. KEY INSIGHTS
   Novel connections and non-obvious findings

4. CONCLUSION
   Synthesized answer with confidence level

ANALYSIS:"""
