"""Graph RAG — Knowledge graph-enhanced retrieval and generation.

Combines traditional vector retrieval with knowledge graph context
to provide entity-aware, relationship-rich answers.
"""

import logging

from langchain_core.documents import Document

from src.retrieval.graph_retriever import GraphRetriever

logger = logging.getLogger(__name__)


def graph_enhanced_retrieval(
    query: str,
    vector_results: list[Document],
    graph_retriever: GraphRetriever,
    top_k: int = 3,
) -> list[Document]:
    """Enhance vector retrieval results with knowledge graph context.

    1. Get entities from vector results
    2. Query knowledge graph for related entities
    3. Merge graph context into retrieval results
    """
    # Get graph results
    graph_results = graph_retriever.search(query, top_k=top_k)

    # Also look up entities mentioned in vector results
    entity_context_docs = []
    for doc in vector_results[:3]:
        entities = doc.metadata.get("entities", [])
        if isinstance(entities, str):
            # Handle serialized entities
            continue
        for entity in entities[:2]:
            if isinstance(entity, dict):
                name = entity.get("name", "")
                context = graph_retriever.get_entity_context(name, depth=1)
                if context:
                    entity_context_docs.append(Document(
                        page_content=f"Knowledge Graph Context for {name}:\n{context}",
                        metadata={
                            "source": "knowledge_graph",
                            "entity": name,
                            "retrieval_method": "graph_entity_lookup",
                        },
                    ))

    # Combine: vector results first, then graph context
    combined = vector_results + graph_results + entity_context_docs

    # Deduplicate by content similarity
    seen_content = set()
    unique: list[Document] = []
    for doc in combined:
        content_key = doc.page_content[:100]
        if content_key not in seen_content:
            seen_content.add(content_key)
            unique.append(doc)

    logger.info(
        f"Graph-enhanced retrieval: {len(vector_results)} vector + "
        f"{len(graph_results)} graph + {len(entity_context_docs)} entity "
        f"→ {len(unique)} unique results"
    )
    return unique


def build_graph_rag_prompt(
    query: str,
    documents: list[Document],
) -> str:
    """Build a prompt that includes both document and graph context."""
    doc_context = []
    graph_context = []

    for doc in documents:
        method = doc.metadata.get("retrieval_method", "unknown")
        if method in ("graph", "graph_entity_lookup"):
            graph_context.append(doc.page_content)
        else:
            source = doc.metadata.get("filename", "unknown")
            doc_context.append(f"[Source: {source}]\n{doc.page_content}")

    prompt_parts = [
        "You are an expert analyst with access to both document knowledge and "
        "an entity relationship graph. Use both sources to provide comprehensive answers.",
        "",
        "DOCUMENT CONTEXT:",
        "\n---\n".join(doc_context) if doc_context else "(No document context available)",
        "",
    ]

    if graph_context:
        prompt_parts.extend([
            "KNOWLEDGE GRAPH CONTEXT (entity relationships):",
            "\n---\n".join(graph_context),
            "",
        ])

    prompt_parts.extend([
        "INSTRUCTIONS:",
        "- Synthesize information from both documents and knowledge graph.",
        "- Highlight connections between entities when relevant.",
        "- Cite your sources.",
        "",
        f"QUESTION: {query}",
        "",
        "ANSWER:",
    ])

    return "\n".join(prompt_parts)
