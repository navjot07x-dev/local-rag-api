"""FastAPI server exposing the Local Document Q&A (RAG) pipeline."""

from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.ingest import delete_document, ingest_document, list_documents
from app.rag import answer_question, check_ollama

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Local Document Q&A (RAG API)",
    description="Upload PDFs/TXT/MD notes and ask questions using local embeddings (ChromaDB) + Ollama.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000, description="Question about your documents")
    top_k: int = Field(default=config.TOP_K, ge=1, le=15, description="Number of chunks to retrieve")
    model: str | None = Field(default=None, description="Optional Ollama model override")
    source_filter: str | None = Field(default=None, description="Optional filename to search within")


@app.get("/", include_in_schema=False)
async def serve_ui():
    """Serve the built-in single-page web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    """Check API health, Ollama connection, installed models, and indexed documents."""
    ollama_status = await check_ollama()
    docs = list_documents()
    return {
        "status": "ok",
        "ollama": ollama_status,
        "default_model": config.OLLAMA_MODEL,
        "documents_count": len(docs),
        "total_chunks": sum(d["chunks"] for d in docs),
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF, TXT, or MD file and index its chunks into ChromaDB."""
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()

    if not filename or ext not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(config.ALLOWED_EXTENSIONS))}",
        )

    file_bytes = await file.read()
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {config.MAX_UPLOAD_MB} MB limit.",
        )

    try:
        result = await run_in_threadpool(ingest_document, file_bytes, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process document: {exc}") from exc

    return {"message": "Document indexed successfully", **result}


@app.get("/documents")
def get_documents():
    """List all indexed documents and their chunk counts."""
    return {"documents": list_documents()}


@app.delete("/documents/{filename}")
def remove_document(filename: str):
    """Remove all indexed chunks for a specific document."""
    safe_name = Path(filename).name
    deleted = delete_document(safe_name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")
    return {"message": f"Deleted '{safe_name}'", "chunks_deleted": deleted}


@app.post("/ask")
async def ask(payload: AskRequest):
    """Run the RAG pipeline: retrieve matching chunks -> build grounded prompt -> call Ollama."""
    try:
        result = await answer_question(
            question=payload.question.strip(),
            top_k=payload.top_k,
            model=payload.model,
            source_filter=payload.source_filter,
        )
        return result
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot reach Ollama at {config.OLLAMA_BASE_URL}. Is Ollama running?",
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama returned an error: {exc.response.text}",
        ) from exc
