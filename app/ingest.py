"""Phase 1 of RAG: Ingestion Pipeline.

Flow:
    PDF / TXT / MD  ->  Extract Text  ->  Split into Chunks  ->  Embed & Save in ChromaDB
"""

import io
import re
import uuid
from typing import Any

import chromadb
from pypdf import PdfReader

from app import config


def get_collection() -> chromadb.Collection:
    """Return (or create) the persistent local ChromaDB collection.

    ChromaDB automatically uses its built-in lightweight embedding model
    (all-MiniLM-L6-v2 via ONNX) to convert text chunks into vectors.
    """
    config.CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DB_DIR))
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # Measure similarity by vector angle
    )


def _clean_text(text: str) -> str:
    """Collapse messy PDF whitespace while preserving paragraph breaks."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Extract text page-by-page from PDF or as a single page for TXT/MD."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages: list[dict[str, Any]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if text:
                pages.append({"page": idx, "text": text})
        return pages

    # Plain text or Markdown
    text = _clean_text(file_bytes.decode("utf-8", errors="ignore"))
    return [{"page": 1, "text": text}] if text else []


def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Split a long string into overlapping chunks.

    Tries to break near a sentence or word boundary when possible so chunks
    stay readable and meaningful for the embedding model.
    """
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks: list[str] = []
    start = 0
    step = max(chunk_size - overlap, 1)

    while start < len(text):
        end = start + chunk_size
        piece = text[start:end]

        # Try not to slice in the middle of a word (unless we're at the end)
        if end < len(text):
            last_break = max(piece.rfind("\n"), piece.rfind(". "), piece.rfind(" "))
            if last_break > chunk_size // 2:
                end = start + last_break + 1
                piece = text[start:end]

        cleaned = piece.strip()
        if cleaned:
            chunks.append(cleaned)

        if end >= len(text):
            break
        start = max(end - overlap, start + step)

    return chunks


def ingest_document(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Process an uploaded file and store its chunks in ChromaDB."""
    pages = extract_pages(file_bytes, filename)
    if not pages:
        raise ValueError("No readable text could be extracted from this file.")

    collection = get_collection()

    # Replace previous version if the same filename is re-uploaded
    existing = collection.get(where={"source": filename})
    if existing and existing.get("ids"):
        collection.delete(ids=existing["ids"])

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    chunk_index = 0
    for page_info in pages:
        page_chunks = chunk_text(page_info["text"])
        for chunk in page_chunks:
            ids.append(f"{filename}-{chunk_index}-{uuid.uuid4().hex[:8]}")
            documents.append(chunk)
            metadatas.append(
                {
                    "source": filename,
                    "page": page_info["page"],
                    "chunk_index": chunk_index,
                }
            )
            chunk_index += 1

    # Batch insert into ChromaDB (embeddings are computed locally right here)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)

    return {
        "filename": filename,
        "pages_with_text": len(pages),
        "chunks_created": len(documents),
    }


def list_documents() -> list[dict[str, Any]]:
    """Return all ingested document filenames and how many chunks each has."""
    collection = get_collection()
    data = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in data.get("metadatas") or []:
        src = meta.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return [{"filename": name, "chunks": count} for name, count in sorted(counts.items())]


def delete_document(filename: str) -> int:
    """Delete all chunks belonging to `filename`. Returns count deleted."""
    collection = get_collection()
    existing = collection.get(where={"source": filename})
    ids = existing.get("ids") or []
    if ids:
        collection.delete(ids=ids)
    return len(ids)
