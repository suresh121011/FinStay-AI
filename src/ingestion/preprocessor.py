"""Text preprocessing and metadata extraction."""

import re
import logging
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Financial entity patterns
FINANCIAL_PATTERNS = {
    "currency": re.compile(r'\$[\d,]+\.?\d*\s*(?:billion|million|B|M|K)?', re.IGNORECASE),
    "percentage": re.compile(r'[\d.]+%'),
    "ratio": re.compile(r'[\d.]+x'),
    "fiscal_year": re.compile(r'FY\d{4}|fiscal\s+year\s+\d{4}', re.IGNORECASE),
    "metric": re.compile(
        r'(?:RevPAR|ADR|EBITDA|FFO|ROIC|ROI|ROE|EPS|P/E|GOPPAR|TRevPAR|NPS)',
        re.IGNORECASE,
    ),
}

# Hotel entity patterns
HOTEL_PATTERNS = {
    "room_type": re.compile(
        r'(?:Deluxe|Executive|Junior|Presidential|Penthouse|Oceanview|Beachfront|Family)\s*'
        r'(?:Room|Suite|Villa)',
        re.IGNORECASE,
    ),
    "price": re.compile(r'\$[\d,]+(?:/night|/person|/hour)?'),
    "rating": re.compile(r'[1-5]/5|[1-5]\s*(?:star|stars)'),
    "time": re.compile(r'\d{1,2}:\d{2}\s*(?:AM|PM)', re.IGNORECASE),
    "amenity": re.compile(
        r'(?:spa|pool|gym|fitness|restaurant|bar|lounge|concierge|WiFi|parking|'
        r'room service|housekeeping|laundry|valet)',
        re.IGNORECASE,
    ),
}


def extract_metadata(document: Document) -> Document:
    """Extract domain-specific metadata from document content."""
    text = document.page_content
    domain = document.metadata.get("domain", "unknown")

    # Extract common metadata
    document.metadata["char_count"] = len(text)
    document.metadata["word_count"] = len(text.split())

    if domain in ("finance", "cross_domain"):
        _extract_financial_metadata(document, text)
    if domain in ("hotel", "cross_domain"):
        _extract_hotel_metadata(document, text)

    # Extract key entities for knowledge graph
    document.metadata["entities"] = _extract_entities(text, domain)

    return document


def _extract_financial_metadata(doc: Document, text: str) -> None:
    """Extract financial-specific metadata."""
    metrics_found = FINANCIAL_PATTERNS["metric"].findall(text)
    if metrics_found:
        doc.metadata["financial_metrics"] = list(set(m.upper() for m in metrics_found))

    currencies = FINANCIAL_PATTERNS["currency"].findall(text)
    if currencies:
        doc.metadata["has_financial_data"] = True
        doc.metadata["currency_mentions"] = len(currencies)

    fy = FINANCIAL_PATTERNS["fiscal_year"].findall(text)
    if fy:
        doc.metadata["fiscal_years"] = list(set(fy))


def _extract_hotel_metadata(doc: Document, text: str) -> None:
    """Extract hotel-specific metadata."""
    room_types = HOTEL_PATTERNS["room_type"].findall(text)
    if room_types:
        doc.metadata["room_types"] = list(set(room_types))

    amenities = HOTEL_PATTERNS["amenity"].findall(text)
    if amenities:
        doc.metadata["amenities"] = list(set(a.lower() for a in amenities))

    ratings = HOTEL_PATTERNS["rating"].findall(text)
    if ratings:
        doc.metadata["has_ratings"] = True


def _extract_entities(text: str, domain: str) -> list[dict[str, str]]:
    """Extract named entities for knowledge graph construction."""
    entities: list[dict[str, str]] = []

    # Company names
    company_pattern = re.compile(
        r'(?:Marriott|Hilton|Hyatt|IHG|Wyndham|Accor|'
        r'Grand Horizon|Coastal Breeze|Host Hotels|Park Hotels|'
        r'Pebblebrook|RLJ Lodging)',
        re.IGNORECASE,
    )
    for match in company_pattern.finditer(text):
        entities.append({"name": match.group(), "type": "COMPANY"})

    # Financial metrics
    for match in FINANCIAL_PATTERNS["metric"].finditer(text):
        entities.append({"name": match.group().upper(), "type": "METRIC"})

    # Deduplicate
    seen = set()
    unique: list[dict[str, str]] = []
    for e in entities:
        key = (e["name"].lower(), e["type"])
        if key not in seen:
            seen.add(key)
            unique.append(e)

    return unique


def preprocess_documents(documents: list[Document]) -> list[Document]:
    """Preprocess and enrich documents with metadata."""
    processed = []
    for doc in documents:
        # Clean text
        doc.page_content = _clean_text(doc.page_content)
        # Extract metadata
        doc = extract_metadata(doc)
        processed.append(doc)

    logger.info(f"Preprocessed {len(processed)} documents")
    return processed


def _clean_text(text: str) -> str:
    """Clean and normalize text content."""
    # Normalize whitespace (keep paragraph structure)
    text = re.sub(r'[ \t]+', ' ', text)
    # Remove excessive newlines (keep max 2)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()
