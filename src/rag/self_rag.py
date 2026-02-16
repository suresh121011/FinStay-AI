"""Self-RAG — Self-reflective generation with hallucination detection.

Self-RAG generates an answer and then critiques it:
1. Generate initial answer from retrieved context
2. Check if the answer is supported by retrieved documents
3. Check for potential hallucinations
4. If issues found, regenerate with stricter grounding
"""

import re
import logging

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def check_answer_grounding(
    answer: str,
    documents: list[Document],
) -> dict:
    """Check how well an answer is grounded in source documents.

    Returns grounding metrics and flags potential hallucinations.
    """
    answer_lower = answer.lower()
    answer_sentences = [s.strip() for s in re.split(r'[.!?]+', answer) if s.strip()]

    # Combine all document text
    doc_text = " ".join(d.page_content.lower() for d in documents)

    grounded_sentences = 0
    ungrounded_sentences = []

    for sentence in answer_sentences:
        if len(sentence) < 10:
            grounded_sentences += 1
            continue

        # Check if key terms from sentence appear in docs
        terms = [t for t in sentence.split() if len(t) > 4]
        if not terms:
            grounded_sentences += 1
            continue

        term_matches = sum(1 for t in terms if t in doc_text)
        match_ratio = term_matches / len(terms)

        if match_ratio >= 0.3:
            grounded_sentences += 1
        else:
            ungrounded_sentences.append(sentence)

    total = max(len(answer_sentences), 1)
    grounding_score = grounded_sentences / total

    # Check for hallucination indicators
    hallucination_flags = _detect_hallucination_indicators(answer, documents)

    return {
        "grounding_score": round(grounding_score, 3),
        "grounded_sentences": grounded_sentences,
        "total_sentences": total,
        "ungrounded_sentences": ungrounded_sentences[:3],  # Top 3
        "hallucination_flags": hallucination_flags,
        "needs_regeneration": grounding_score < 0.5 or len(hallucination_flags) > 0,
    }


def _detect_hallucination_indicators(
    answer: str, documents: list[Document]
) -> list[str]:
    """Detect common hallucination patterns."""
    flags = []
    doc_text = " ".join(d.page_content for d in documents)

    # Check for specific numbers not in source docs
    answer_numbers = re.findall(r'\$[\d,.]+\s*(?:billion|million|B|M)?', answer)
    for num in answer_numbers:
        if num not in doc_text:
            flags.append(f"Unsourced number: {num}")

    # Check for specific percentages not in source docs
    answer_pcts = re.findall(r'[\d.]+%', answer)
    for pct in answer_pcts:
        if pct not in doc_text:
            flags.append(f"Unsourced percentage: {pct}")

    # Check for definitive claims without source backing
    definitive_phrases = [
        "always", "never", "guaranteed", "certainly",
        "without a doubt", "100%", "proven fact",
    ]
    for phrase in definitive_phrases:
        if phrase in answer.lower():
            flags.append(f"Overly definitive claim: '{phrase}'")

    return flags


def build_self_rag_prompt(
    query: str,
    documents: list[Document],
    previous_answer: str | None = None,
    grounding_result: dict | None = None,
) -> str:
    """Build a prompt with self-reflection instructions.

    If a previous answer failed grounding checks, include feedback
    for the model to generate a better-grounded answer.
    """
    context = "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('filename', 'unknown')} | "
        f"Domain: {doc.metadata.get('domain', 'unknown')}]\n{doc.page_content}"
        for doc in documents
    )

    prompt_parts = [
        "You are an expert AI assistant that provides accurate, well-grounded answers.",
        "",
        "INSTRUCTIONS:",
        "1. ONLY use information from the provided context documents.",
        "2. If the context doesn't contain enough information, say so explicitly.",
        "3. Cite which source document supports each claim you make.",
        "4. Never fabricate statistics, numbers, or facts.",
        "5. Use hedging language ('according to the data', 'the report indicates') "
        "rather than definitive claims.",
    ]

    if previous_answer and grounding_result:
        prompt_parts.extend([
            "",
            "SELF-REFLECTION FEEDBACK:",
            f"Your previous answer had a grounding score of {grounding_result['grounding_score']:.1%}.",
        ])
        if grounding_result.get("hallucination_flags"):
            prompt_parts.append("Issues detected:")
            for flag in grounding_result["hallucination_flags"]:
                prompt_parts.append(f"  - {flag}")
        prompt_parts.extend([
            "",
            "Please regenerate a more accurate answer that is strictly grounded "
            "in the provided documents. Remove any unsupported claims.",
        ])

    prompt_parts.extend([
        "",
        f"CONTEXT DOCUMENTS:\n{context}",
        "",
        f"QUESTION: {query}",
        "",
        "ANSWER (cite sources, avoid hallucinations):",
    ])

    return "\n".join(prompt_parts)


def self_rag_metadata(grounding_result: dict) -> dict:
    """Create metadata dict from a self-RAG evaluation."""
    return {
        "rag_strategy": "self_rag",
        "grounding_score": grounding_result["grounding_score"],
        "hallucination_flags": len(grounding_result.get("hallucination_flags", [])),
        "was_regenerated": grounding_result.get("needs_regeneration", False),
    }
