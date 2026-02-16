"""Build the knowledge graph from ingested documents."""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.ingestion.loader import load_all_domains
from src.ingestion.chunker import chunk_documents
from src.ingestion.preprocessor import preprocess_documents
from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder
from src.knowledge_graph.graph_query import get_central_entities, find_cross_domain_connections

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

GRAPH_PATH = config.ROOT_DIR / "knowledge_graph.json"


def main():
    logger.info("=" * 60)
    logger.info("FinStay AI — Knowledge Graph Builder")
    logger.info("=" * 60)

    # Load and preprocess documents
    logger.info("\n[1/3] Loading documents...")
    all_docs = load_all_domains(config.DATA_DIR)
    all_documents = []
    for domain, docs in all_docs.items():
        docs = preprocess_documents(docs)
        chunks = chunk_documents(docs)
        all_documents.extend(chunks)
        logger.info(f"  {domain}: {len(chunks)} chunks")

    # Build graph
    logger.info("\n[2/3] Building knowledge graph...")
    builder = KnowledgeGraphBuilder()
    graph = builder.build_from_documents(all_documents)

    # Save graph
    builder.save_graph(GRAPH_PATH)

    # Report
    logger.info("\n[3/3] Graph Statistics:")
    stats = builder.get_graph_stats()
    for key, value in stats.items():
        logger.info(f"  {key}: {value}")

    logger.info("\nMost Central Entities:")
    central = get_central_entities(graph, top_k=10)
    for entity in central:
        logger.info(
            f"  {entity['entity']} ({entity['type']}) — "
            f"centrality: {entity['centrality']:.4f}, "
            f"connections: {entity['connections']}"
        )

    logger.info("\nCross-Domain Connections:")
    cross_domain = find_cross_domain_connections(graph)
    for conn in cross_domain[:5]:
        logger.info(f"  {conn}")

    logger.info("\n" + "=" * 60)
    logger.info(f"Knowledge graph saved to {GRAPH_PATH}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
