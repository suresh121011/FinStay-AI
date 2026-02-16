"""Advanced chunking strategies for document processing."""

import re
import logging
from typing import Optional

from langchain_core.documents import Document

import config

logger = logging.getLogger(__name__)


def semantic_chunk(
    document: Document,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[Document]:
    """Split document using semantic-aware boundaries.

    Prioritizes splitting at section headers, paragraph breaks,
    and sentence boundaries rather than arbitrary character positions.
    """
    text = document.page_content
    metadata = document.metadata.copy()

    # Try to split at section headers first
    sections = re.split(r'\n(?=[A-Z][A-Z\s&:]+\n|(?:SECTION|CHAPTER|ITEM|Q:)\s)', text)

    chunks: list[Document] = []
    current_chunk = ""
    chunk_index = 0

    for section in sections:
        paragraphs = section.split("\n\n")
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) + 2 <= chunk_size:
                current_chunk = f"{current_chunk}\n\n{para}" if current_chunk else para
            else:
                # Save current chunk if it has content
                if current_chunk:
                    chunk_meta = metadata.copy()
                    chunk_meta["chunk_index"] = chunk_index
                    chunk_meta["chunk_type"] = "semantic"
                    # Extract a title from the first line if it looks like a header
                    first_line = current_chunk.split("\n")[0].strip()
                    if len(first_line) < 100 and first_line.isupper() or first_line.endswith(":"):
                        chunk_meta["section_title"] = first_line

                    chunks.append(Document(
                        page_content=current_chunk.strip(),
                        metadata=chunk_meta,
                    ))
                    chunk_index += 1

                # Handle paragraphs larger than chunk_size
                if len(para) > chunk_size:
                    sub_chunks = _split_long_paragraph(para, chunk_size, chunk_overlap)
                    for sc in sub_chunks:
                        chunk_meta = metadata.copy()
                        chunk_meta["chunk_index"] = chunk_index
                        chunk_meta["chunk_type"] = "sentence_split"
                        chunks.append(Document(
                            page_content=sc.strip(),
                            metadata=chunk_meta,
                        ))
                        chunk_index += 1
                    current_chunk = ""
                else:
                    current_chunk = para

    # Don't forget the last chunk
    if current_chunk.strip():
        chunk_meta = metadata.copy()
        chunk_meta["chunk_index"] = chunk_index
        chunk_meta["chunk_type"] = "semantic"
        chunks.append(Document(
            page_content=current_chunk.strip(),
            metadata=chunk_meta,
        ))

    logger.info(
        f"Chunked '{metadata.get('filename', 'unknown')}' into {len(chunks)} chunks"
    )
    return chunks


def _split_long_paragraph(
    text: str, chunk_size: int, overlap: int
) -> list[str]:
    """Split a long paragraph at sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = f"{current} {sentence}" if current else sentence
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Chunk a list of documents using semantic chunking."""
    all_chunks: list[Document] = []
    for doc in documents:
        chunks = semantic_chunk(doc)
        all_chunks.extend(chunks)

    logger.info(f"Total chunks created: {len(all_chunks)}")
    return all_chunks
