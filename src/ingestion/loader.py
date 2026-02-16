"""Document loaders for various file formats."""

import logging
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def load_text_file(file_path: Path, domain: str) -> list[Document]:
    """Load a plain text file as a Document with metadata."""
    text = file_path.read_text(encoding="utf-8")
    metadata = {
        "source": str(file_path),
        "filename": file_path.name,
        "domain": domain,
        "file_type": "txt",
    }
    return [Document(page_content=text, metadata=metadata)]


def load_directory(
    directory: Path,
    domain: str,
    glob_pattern: str = "**/*.*",
) -> list[Document]:
    """Load all supported files from a directory tree."""
    documents: list[Document] = []
    supported_extensions = {".txt", ".md", ".csv", ".json"}

    for file_path in directory.rglob("*"):
        if file_path.suffix.lower() not in supported_extensions:
            continue
        if file_path.is_dir():
            continue
        try:
            docs = load_text_file(file_path, domain)
            # Add subdirectory info as category
            relative = file_path.relative_to(directory)
            if len(relative.parts) > 1:
                docs[0].metadata["category"] = relative.parts[0]
            documents.extend(docs)
            logger.info(f"Loaded {file_path.name} ({domain})")
        except Exception as e:
            logger.warning(f"Failed to load {file_path}: {e}")

    logger.info(f"Loaded {len(documents)} documents from {directory} ({domain})")
    return documents


def load_all_domains(data_dir: Path) -> dict[str, list[Document]]:
    """Load documents from all domain directories."""
    domains = {
        "finance": data_dir / "finance",
        "hotel": data_dir / "hotel",
        "cross_domain": data_dir / "cross_domain",
    }

    all_docs: dict[str, list[Document]] = {}
    for domain_name, domain_path in domains.items():
        if domain_path.exists():
            all_docs[domain_name] = load_directory(domain_path, domain_name)
        else:
            logger.warning(f"Domain directory not found: {domain_path}")
            all_docs[domain_name] = []

    total = sum(len(v) for v in all_docs.values())
    logger.info(f"Total documents loaded: {total}")
    return all_docs
