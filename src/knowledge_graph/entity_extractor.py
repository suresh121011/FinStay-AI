"""Entity extraction for knowledge graph construction."""

import re
import logging

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Entity patterns
COMPANY_PATTERN = re.compile(
    r'\b(?:Marriott\s*(?:International)?|Hilton\s*(?:Worldwide)?|Hyatt\s*(?:Hotels)?|'
    r'IHG|InterContinental|Wyndham|Accor|'
    r'Grand\s+Horizon|Coastal\s+Breeze|'
    r'Host\s+Hotels|Park\s+Hotels|Pebblebrook|RLJ\s+Lodging|'
    r'Oracle|Mews|Cloudbeds|Duetto|IDeaS)\b',
    re.IGNORECASE,
)

METRIC_PATTERN = re.compile(
    r'\b(?:RevPAR|ADR|EBITDA|FFO|AFFO|ROIC|ROI|ROE|EPS|GOPPAR|TRevPAR|'
    r'NPS|P/E\s*ratio|Cap\s*Rate|Debt.to.EBITDA)\b',
    re.IGNORECASE,
)

BRAND_PATTERN = re.compile(
    r'\b(?:Waldorf\s+Astoria|Conrad|DoubleTree|Embassy\s+Suites|Hampton|'
    r'Hilton\s+Garden\s+Inn|Marriott\s+Bonvoy|Hilton\s+Honors|'
    r'Grand\s+Rewards)\b',
    re.IGNORECASE,
)

CONCEPT_PATTERN = re.compile(
    r'\b(?:asset.light\s+model|revenue\s+management|dynamic\s+pricing|'
    r'loyalty\s+program|overbooking|franchise\s+agreement|'
    r'management\s+agreement|green\s+certification|LEED|ESG|'
    r'digital\s+key|smart\s+room|IoT|AI\s+concierge)\b',
    re.IGNORECASE,
)

SEGMENT_PATTERN = re.compile(
    r'\b(?:luxury|upper\s+upscale|upscale|upper\s+midscale|midscale|economy|'
    r'extended.stay|resort|boutique|lifestyle)\b',
    re.IGNORECASE,
)


def extract_entities(document: Document) -> list[dict]:
    """Extract entities from a document for knowledge graph construction."""
    text = document.page_content
    domain = document.metadata.get("domain", "unknown")
    source = document.metadata.get("filename", "unknown")
    entities = []

    # Extract companies
    for match in COMPANY_PATTERN.finditer(text):
        entities.append({
            "name": _normalize(match.group()),
            "type": "COMPANY",
            "domain": domain,
            "source": source,
            "position": match.start(),
        })

    # Extract metrics
    for match in METRIC_PATTERN.finditer(text):
        entities.append({
            "name": match.group().upper(),
            "type": "METRIC",
            "domain": domain,
            "source": source,
            "position": match.start(),
        })

    # Extract brands
    for match in BRAND_PATTERN.finditer(text):
        entities.append({
            "name": _normalize(match.group()),
            "type": "BRAND",
            "domain": domain,
            "source": source,
            "position": match.start(),
        })

    # Extract concepts
    for match in CONCEPT_PATTERN.finditer(text):
        entities.append({
            "name": _normalize(match.group()),
            "type": "CONCEPT",
            "domain": domain,
            "source": source,
            "position": match.start(),
        })

    # Extract segments
    for match in SEGMENT_PATTERN.finditer(text):
        entities.append({
            "name": _normalize(match.group()),
            "type": "SEGMENT",
            "domain": domain,
            "source": source,
            "position": match.start(),
        })

    # Deduplicate
    seen = set()
    unique = []
    for e in entities:
        key = (e["name"].lower(), e["type"])
        if key not in seen:
            seen.add(key)
            unique.append(e)

    return unique


def extract_relationships(
    document: Document, entities: list[dict]
) -> list[dict]:
    """Extract relationships between entities based on co-occurrence.

    Entities appearing in the same sentence or nearby context
    are likely related.
    """
    text = document.page_content
    relationships = []

    # Sort entities by position
    sorted_entities = sorted(entities, key=lambda e: e.get("position", 0))

    # Find co-occurring entities (within 300 character window)
    window = 300
    for i, e1 in enumerate(sorted_entities):
        for j, e2 in enumerate(sorted_entities[i + 1:], i + 1):
            pos_diff = abs(e2.get("position", 0) - e1.get("position", 0))
            if pos_diff > window:
                break

            # Determine relationship type
            rel = _infer_relationship(e1, e2, text)
            if rel:
                relationships.append({
                    "source": e1["name"],
                    "target": e2["name"],
                    "relation": rel,
                    "source_type": e1["type"],
                    "target_type": e2["type"],
                })

    return relationships


def _infer_relationship(
    entity1: dict, entity2: dict, context: str
) -> str | None:
    """Infer the type of relationship between two entities."""
    t1, t2 = entity1["type"], entity2["type"]

    if t1 == "COMPANY" and t2 == "BRAND":
        return "owns_brand"
    elif t1 == "COMPANY" and t2 == "METRIC":
        return "measured_by"
    elif t1 == "COMPANY" and t2 == "CONCEPT":
        return "implements"
    elif t1 == "COMPANY" and t2 == "SEGMENT":
        return "operates_in"
    elif t1 == "BRAND" and t2 == "SEGMENT":
        return "targets_segment"
    elif t1 == "CONCEPT" and t2 == "METRIC":
        return "impacts"
    elif t1 == "METRIC" and t2 == "METRIC":
        return "related_metric"
    elif t1 == "COMPANY" and t2 == "COMPANY":
        return "competes_with"
    elif t1 == t2:
        return "related_to"
    else:
        return "associated_with"


def _normalize(text: str) -> str:
    """Normalize entity name."""
    return " ".join(text.split()).title()
