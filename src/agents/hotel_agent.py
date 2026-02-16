"""Hotel Domain Agent — Specialized in hospitality document analysis."""

import logging

import config

logger = logging.getLogger(__name__)


def get_hotel_prompt(query: str, context: str) -> str:
    """Build a hotel/hospitality-specialized prompt."""
    return f"""{config.HOTEL_AGENT_PROMPT}

CONTEXT FROM HOTEL & HOSPITALITY DOCUMENTS:
{context}

USER QUESTION: {query}

Provide a helpful, guest-oriented answer. Include:
1. Direct answer to the question
2. Specific policies, rates, or procedures from the documents
3. Practical recommendations where applicable
4. Source citations

ANSWER:"""


def format_hotel_data(documents: list) -> str:
    """Format hotel documents with domain-specific structure."""
    parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("filename", "unknown")
        category = doc.metadata.get("category", "general")
        amenities = doc.metadata.get("amenities", [])
        room_types = doc.metadata.get("room_types", [])

        header = f"[Document {i}] Source: {source} | Category: {category}"
        if amenities and isinstance(amenities, list):
            header += f" | Amenities: {', '.join(amenities[:5])}"
        if room_types and isinstance(room_types, list):
            header += f" | Rooms: {', '.join(room_types[:3])}"

        parts.append(f"{header}\n{doc.page_content}")

    return "\n\n---\n\n".join(parts)
