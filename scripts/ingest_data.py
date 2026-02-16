"""Data ingestion script — Load, chunk, embed, and index all documents."""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.ingestion.loader import load_all_domains
from src.ingestion.chunker import chunk_documents
from src.ingestion.preprocessor import preprocess_documents
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_store import BM25Store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 60)
    logger.info("FinStay AI — Data Ingestion Pipeline")
    logger.info("=" * 60)

    # Step 1: Load documents
    logger.info("\n[1/4] Loading documents...")
    all_docs = load_all_domains(config.DATA_DIR)
    for domain, docs in all_docs.items():
        logger.info(f"  {domain}: {len(docs)} documents")

    # Step 2: Preprocess
    logger.info("\n[2/4] Preprocessing documents...")
    for domain in all_docs:
        all_docs[domain] = preprocess_documents(all_docs[domain])

    # Step 3: Chunk
    logger.info("\n[3/4] Chunking documents...")
    chunked: dict[str, list] = {}
    for domain, docs in all_docs.items():
        chunked[domain] = chunk_documents(docs)
        logger.info(f"  {domain}: {len(chunked[domain])} chunks")

    # Step 4: Index into vector store and BM25
    logger.info("\n[4/4] Indexing into vector store & BM25...")
    vector_store = VectorStore()
    bm25_store = BM25Store()

    for domain, chunks in chunked.items():
        vector_store.add_documents(chunks, domain)
        bm25_store.add_documents(chunks, domain)

    # Report
    logger.info("\n" + "=" * 60)
    logger.info("Ingestion Complete!")
    logger.info(f"Vector Store: {vector_store.get_stats()}")
    logger.info(f"BM25 Store: {bm25_store.get_stats()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
