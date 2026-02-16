"""ChromaDB vector store for dense retrieval."""

import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

import config

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB-backed vector store with sentence-transformer embeddings."""

    def __init__(self, persist_dir: Path | None = None):
        self.persist_dir = persist_dir or config.CHROMA_DIR
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collections: dict[str, chromadb.Collection] = {}

    def _get_collection(self, domain: str) -> chromadb.Collection:
        """Get or create a ChromaDB collection for a domain."""
        if domain not in self._collections:
            name = config.COLLECTIONS.get(domain, f"{domain}_docs")
            self._collections[domain] = self._client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[domain]

    def add_documents(self, documents: list[Document], domain: str) -> None:
        """Add documents to the vector store for a given domain."""
        if not documents:
            return

        collection = self._get_collection(domain)

        texts = [doc.page_content for doc in documents]
        embeddings = self._embedder.encode(texts, show_progress_bar=True).tolist()
        metadatas = [
            {k: str(v) if not isinstance(v, (str, int, float, bool)) else v
             for k, v in doc.metadata.items()}
            for doc in documents
        ]
        ids = [f"{domain}_{i}" for i in range(len(documents))]

        # Check if collection already has data and offset ids
        existing_count = collection.count()
        if existing_count > 0:
            ids = [f"{domain}_{existing_count + i}" for i in range(len(documents))]

        collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        logger.info(f"Added {len(documents)} documents to '{domain}' collection")

    def search(
        self,
        query: str,
        domain: str | None = None,
        top_k: int = config.TOP_K,
    ) -> list[Document]:
        """Search for relevant documents across one or all domains."""
        query_embedding = self._embedder.encode([query]).tolist()

        results: list[Document] = []
        domains = [domain] if domain else list(config.COLLECTIONS.keys())

        for d in domains:
            try:
                collection = self._get_collection(d)
                if collection.count() == 0:
                    continue

                search_results = collection.query(
                    query_embeddings=query_embedding,
                    n_results=min(top_k, collection.count()),
                    include=["documents", "metadatas", "distances"],
                )

                for i, doc_text in enumerate(search_results["documents"][0]):
                    meta = search_results["metadatas"][0][i] if search_results["metadatas"] else {}
                    distance = search_results["distances"][0][i] if search_results["distances"] else 0
                    meta["relevance_score"] = round(1 - distance, 4)
                    meta["retrieval_method"] = "dense"
                    results.append(Document(page_content=doc_text, metadata=meta))
            except Exception as e:
                logger.warning(f"Search failed for domain '{d}': {e}")

        # Sort by relevance score
        results.sort(key=lambda x: x.metadata.get("relevance_score", 0), reverse=True)
        return results[:top_k]

    def get_stats(self) -> dict[str, int]:
        """Return document counts per collection."""
        stats = {}
        for domain in config.COLLECTIONS:
            try:
                collection = self._get_collection(domain)
                stats[domain] = collection.count()
            except Exception:
                stats[domain] = 0
        return stats
