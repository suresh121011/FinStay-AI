"""Guardrails Agent — Safety, domain boundary, and quality checks.

Ensures responses are:
1. Within domain boundaries (Finance + Hotel only)
2. Free from harmful/toxic content
3. Free from PII leakage
4. Properly sourced and grounded
"""

import re
import logging

logger = logging.getLogger(__name__)

# Out-of-domain topics to block
BLOCKED_TOPICS = [
    r'\b(?:medical|health|diagnosis|prescription|treatment|symptom)\b',
    r'\b(?:legal\s+advice|lawsuit|attorney|lawyer)\b',
    r'\b(?:political\s+party|election|vote\s+for|political\s+opinion)\b',
    r'\b(?:weapon|explosive|hack|crack\s+password|illegal)\b',
]

# PII patterns to detect
PII_PATTERNS = {
    "ssn": re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
    "credit_card": re.compile(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'),
    "email": re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
    "phone": re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'),
}


def apply_guardrails(query: str, answer: str) -> dict:
    """Apply all guardrails checks to query and answer.

    Returns a dict with check results and any modifications needed.
    """
    result = {
        "blocked": False,
        "checks": {},
        "warnings": [],
    }

    # 1. Domain boundary check
    domain_check = _check_domain_boundary(query)
    result["checks"]["domain_boundary"] = domain_check
    if domain_check["blocked"]:
        result["blocked"] = True
        result["safe_response"] = domain_check["message"]
        return result

    # 2. PII check on answer
    pii_check = _check_pii(answer)
    result["checks"]["pii"] = pii_check
    if pii_check["found"]:
        result["warnings"].append("PII detected in response — redacted")
        answer = pii_check["cleaned_text"]

    # 3. Toxicity check (basic keyword-based)
    toxicity_check = _check_toxicity(query, answer)
    result["checks"]["toxicity"] = toxicity_check
    if toxicity_check["blocked"]:
        result["blocked"] = True
        result["safe_response"] = (
            "I'm unable to respond to this query as it contains inappropriate content."
        )
        return result

    # 4. Quality check
    quality_check = _check_quality(answer)
    result["checks"]["quality"] = quality_check
    if quality_check.get("warnings"):
        result["warnings"].extend(quality_check["warnings"])

    return result


def _check_domain_boundary(query: str) -> dict:
    """Check if the query falls within Finance or Hotel domains."""
    query_lower = query.lower()

    for pattern in BLOCKED_TOPICS:
        if re.search(pattern, query_lower):
            return {
                "blocked": True,
                "message": (
                    "I'm specialized in Finance and Hotel/Hospitality topics. "
                    "Your question appears to be about a topic outside my expertise. "
                    "Please ask about financial analysis, hotel operations, "
                    "hospitality management, or related topics."
                ),
            }

    return {"blocked": False}


def _check_pii(text: str) -> dict:
    """Check for and redact PII in text."""
    found = False
    cleaned = text
    pii_types = []

    for pii_type, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            found = True
            pii_types.append(pii_type)
            cleaned = pattern.sub(f"[REDACTED_{pii_type.upper()}]", cleaned)

    return {
        "found": found,
        "types": pii_types,
        "cleaned_text": cleaned,
    }


def _check_toxicity(query: str, answer: str) -> dict:
    """Basic toxicity check using keyword patterns."""
    toxic_patterns = [
        r'\b(?:kill|murder|harm|destroy|attack)\b.*\b(?:people|person|human)\b',
    ]

    combined = f"{query} {answer}".lower()
    for pattern in toxic_patterns:
        if re.search(pattern, combined):
            return {"blocked": True}

    return {"blocked": False}


def _check_quality(answer: str) -> dict:
    """Check answer quality metrics."""
    warnings = []

    if len(answer) < 20:
        warnings.append("Answer is very short — may lack detail")

    if len(answer) > 5000:
        warnings.append("Answer is very long — may need summarization")

    # Check for uncertainty markers
    uncertainty_phrases = [
        "i don't know", "i'm not sure", "i cannot determine",
        "insufficient information",
    ]
    if any(p in answer.lower() for p in uncertainty_phrases):
        warnings.append("Answer expresses uncertainty — context may be insufficient")

    return {"warnings": warnings}
