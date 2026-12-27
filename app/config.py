"""Central configuration for the Local RAG API.

Values can be overridden using environment variables or a `.env` file
so secrets and machine-specific settings never get hardcoded into Git.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Ollama connection settings
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct-q4_K_M")

# Text chunking parameters
# CHUNK_SIZE: max characters per chunk sent to the embedding model.
# CHUNK_OVERLAP: repeated characters between adjacent chunks so ideas aren't cut in half.
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval setting: how many top matching chunks to pass to the LLM
TOP_K: int = int(os.getenv("TOP_K", "8"))

# Upload limits
MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", "25"))
ALLOWED_EXTENSIONS: set[str] = {".pdf", ".txt", ".md"}

# Persistent ChromaDB location on disk
CHROMA_DB_DIR: Path = Path(os.getenv("CHROMA_DB_DIR", str(BASE_DIR / "data" / "chroma_db")))
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "documents")
