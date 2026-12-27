# Local Document Q&A (RAG API)

A 100% local, privacy-first **Retrieval-Augmented Generation (RAG)** API and web interface built with **FastAPI**, **ChromaDB**, and **Ollama**. Upload PDF, TXT, or Markdown documents and ask questions grounded directly in your files—with exact source and page citations.

## How It Works

```text
Phase 1 — Ingestion (once per file)
  PDF / TXT / MD  ->  Extract Text  ->  Overlapping Chunks  ->  Local Embeddings  ->  ChromaDB

Phase 2 — Q&A (every question)
  Question
    ├── Vector Search (ChromaDB cosine similarity — meaning)
    └── BM25 Keyword + Phrase Boost (exact terms like 'ORACLE', 'CSL2023')
          ↓
    Weighted Reciprocal Rank Fusion (RRF)
          ↓
    Grounded Prompt  ->  Ollama LLM  ->  Answer + Source Citations
```

## Evaluation Benchmark (Real 98-page University Syllabus PDF)

Tested with 6 diverse questions (`qwen2.5:3b`) across 3 iterations:

| Iteration | Setup | Score | Key Improvement |
|---|---|---|---|
| **v1** | Vector only (`CHUNK_SIZE=600`, `k=4`) | `2 Pass / 1 Partial / 3 Fail` | Baseline offline RAG working |
| **v2** | Hybrid Vector + BM25 RRF (`CHUNK_SIZE=600`, `k=8`) | `4 Pass / 1 Safe Refusal / 1 Wrong Src` | Fixed Oracle RDBMS & Sem 4 fact lookups |
| **v3** | Hybrid + Exact-Phrase Boost (`CHUNK_SIZE=1200`, `k=8`) | **`5 Pass / 1 Partial / 0 Fail`** | Fixed Data Communications ranking & Sem 3/4 cross-semester tables, 0 hallucinations |

## Features

- **100% Offline & Private** — No cloud API keys required. Embeddings run locally via ChromaDB (`all-MiniLM-L6-v2` ONNX) and generation runs via Ollama.
- **Page-Aware Chunking** — Splits documents into overlapping chunks while preserving page numbers for accurate citations.
- **Semantic Vector Search** — Uses cosine similarity in ChromaDB to find relevant passages by meaning, not just exact keywords.
- **Source Filtering** — Query across all documents or restrict answers to a single file.
- **Model Switcher** — Automatically detects locally installed Ollama models.
- **Built-in Web UI & Interactive API Docs** — Ready at `/` and `/docs`.

## Tech Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn, HTTPX
- **Document Parsing:** `pypdf`
- **Vector Database & Embeddings:** ChromaDB (persistent local storage)
- **LLM Runtime:** Ollama

## Quick Start

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment (optional)**
   ```powershell
   copy .env.example .env
   ```
   Make sure `OLLAMA_MODEL` matches a model you have pulled in Ollama (e.g., `qwen2.5:7b-instruct-q4_K_M` or `qwen2.5:3b`).

4. **Start Ollama** (if not already running) and **run the API server**
   ```powershell
   uvicorn app.main:app --reload
   ```

5. **Open in your browser**
   - Web UI: `http://127.0.0.1:8000`
   - Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check API status, Ollama connection, and indexed counts |
| `POST` | `/upload` | Upload and index a `.pdf`, `.txt`, or `.md` file |
| `GET` | `/documents` | List all indexed documents and chunk counts |
| `DELETE` | `/documents/{filename}` | Delete a document's chunks from ChromaDB |
| `POST` | `/ask` | Ask a question and get a grounded answer + citations |

### Example Request (`POST /ask`)

```json
{
  "question": "What are the main advantages of database normalization?",
  "top_k": 4
}
```

## Project Structure

```text
local-rag-api/
├── app/
│   ├── __init__.py
│   ├── config.py        # Env-driven configuration
│   ├── ingest.py        # PDF/TXT extraction, chunking, ChromaDB indexing
│   ├── rag.py           # Vector retrieval, prompt grounding, Ollama client
│   ├── main.py          # FastAPI routes and validation
│   └── static/
│       └── index.html   # Single-page web UI
├── samples/
│   └── dbms_notes.txt   # Sample BCA notes for instant testing
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## License

MIT
