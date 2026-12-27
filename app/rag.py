"""Phase 2 of RAG: Hybrid Retrieval (Vector + BM25) & Generation Pipeline.

Flow:
    Question
      ├── Vector Search (ChromaDB cosine similarity — catches meaning)
      └── BM25 Keyword Search (catches exact terms like 'ORACLE', 'CSL2023', 'Sem 4')
            ↓
      Reciprocal Rank Fusion (RRF) combines both rankings
            ↓
      Grounded Prompt  ->  Local LLM (Ollama)  ->  Answer + Citations
"""

import math
import re
from collections import Counter
from typing import Any

import httpx

from app import config
from app.ingest import get_collection

# Common filler words ignored by BM25 keyword scoring
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "me", "of", "on", "or", "tell", "that", "the", "this", "to",
    "what", "which", "who", "about", "between", "all", "can", "you", "does",
}


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with simple synonym expansion for 'sem'."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    expanded: list[str] = []
    roman = {"1": "i", "2": "ii", "3": "iii", "4": "iv", "5": "v", "6": "vi"}
    for i, t in enumerate(tokens):
        if t in _STOPWORDS:
            continue
        expanded.append(t)
        # Help match "sem 4" <-> "semester iv"
        if t == "sem":
            expanded.append("semester")
        if t in roman and i > 0 and tokens[i - 1] in {"sem", "semester"}:
            expanded.append(roman[t])
    return expanded


def _extract_bigrams(tokens: list[str]) -> set[str]:
    """Build adjacent word pairs (bigrams) so exact phrases like 'data communications' get boosted."""
    return {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}


def _bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Pure-Python BM25 keyword scoring with exact-phrase (bigram) boosting."""
    q_tokens = _tokenize(query)
    if not q_tokens or not documents:
        return [0.0] * len(documents)

    q_bigrams = _extract_bigrams(q_tokens)
    doc_tokens = [_tokenize(d) for d in documents]
    doc_bigrams = [_extract_bigrams(t) for t in doc_tokens]
    n_docs = len(doc_tokens)
    avg_len = sum(len(t) for t in doc_tokens) / max(n_docs, 1)

    # Document frequency for each query term
    df: dict[str, int] = {}
    for term in set(q_tokens):
        df[term] = sum(1 for tokens in doc_tokens if term in tokens)

    scores: list[float] = []
    for tokens, bigrams in zip(doc_tokens, doc_bigrams):
        counts = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0
        for term in q_tokens:
            freq = counts.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / max(avg_len, 1.0)))
            score += idf * (freq * (k1 + 1.0)) / denom

        # Exact phrase bonus: rewards chunks containing adjacent query words together
        phrase_hits = len(q_bigrams & bigrams)
        if phrase_hits > 0:
            score += phrase_hits * 4.0

        scores.append(score)
    return scores


def retrieve_context(
    question: str,
    top_k: int = config.TOP_K,
    source_filter: str | None = None,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Hybrid search combining ChromaDB vector similarity and BM25 using RRF."""
    collection = get_collection()
    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    where_clause = {"source": source_filter} if source_filter else None

    # 1. Fetch all candidate chunks for BM25 keyword scoring
    all_data = collection.get(where=where_clause, include=["documents", "metadatas"])
    all_ids = all_data.get("ids") or []
    all_docs = all_data.get("documents") or []
    all_metas = all_data.get("metadatas") or []

    if not all_ids:
        return []

    # 2. Vector search via ChromaDB (fetch a wider candidate pool for fusion)
    pool_size = min(max(top_k * 4, 24), len(all_ids))
    vec_results = collection.query(
        query_texts=[question],
        n_results=pool_size,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    vec_ids = (vec_results.get("ids") or [[]])[0]
    vec_dists = (vec_results.get("distances") or [[]])[0]

    vec_rank: dict[str, int] = {}
    vec_sim: dict[str, float] = {}
    for rank, (doc_id, dist) in enumerate(zip(vec_ids, vec_dists), start=1):
        vec_rank[doc_id] = rank
        vec_sim[doc_id] = round(max(0.0, 1.0 - float(dist)), 3)

    # 3. BM25 keyword search over the candidate documents
    bm25_list = _bm25_scores(question, all_docs)
    bm25_by_id = {doc_id: score for doc_id, score in zip(all_ids, bm25_list)}

    bm25_ranked_ids = [
        doc_id for doc_id, score in sorted(bm25_by_id.items(), key=lambda kv: kv[1], reverse=True)
        if score > 0
    ]
    bm25_rank: dict[str, int] = {doc_id: rank for rank, doc_id in enumerate(bm25_ranked_ids, start=1)}

    # 4. Fuse rankings with weighted Reciprocal Rank Fusion (RRF)
    # Vector meaning gets slightly higher weight (1.1) alongside exact BM25 + phrase matching (1.0).
    id_to_idx = {doc_id: idx for idx, doc_id in enumerate(all_ids)}
    fused_scores: list[tuple[str, float]] = []
    for doc_id in all_ids:
        score = 0.0
        if doc_id in vec_rank:
            score += 1.1 / (rrf_k + vec_rank[doc_id])
        if doc_id in bm25_rank:
            score += 1.0 / (rrf_k + bm25_rank[doc_id])
        if score > 0:
            fused_scores.append((doc_id, score))

    fused_scores.sort(key=lambda kv: kv[1], reverse=True)

    # Build final top_k list
    chunks: list[dict[str, Any]] = []
    for doc_id, rrf_score in fused_scores[:top_k]:
        idx = id_to_idx[doc_id]
        meta = all_metas[idx]
        chunks.append(
            {
                "text": all_docs[idx],
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", 1),
                "chunk_index": meta.get("chunk_index", 0),
                "similarity": vec_sim.get(doc_id, 0.0),
                "keyword_score": round(bm25_by_id.get(doc_id, 0.0), 2),
                "rrf_score": round(rrf_score, 4),
            }
        )
    return chunks


def build_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Wrap retrieved chunks and the user's question into a strictly grounded prompt."""
    context_blocks = [
        f"[Source {i}: {c['source']} (Page {c['page']})]\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    return (
        "You are a precise document assistant.\n"
        "Answer the user's question using ONLY the context provided below.\n"
        "Pay close attention to section headings, semester numbers, course codes, and labels "
        "so you never mix up details from different sections or semesters.\n"
        "Cite the source number like [Source 1] when referencing facts.\n"
        "If the answer is not clearly supported by the context, say: "
        "\"I couldn't find the answer in the uploaded documents.\"\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


async def call_ollama(prompt: str, model: str | None = None) -> str:
    """Send the grounded prompt to the local Ollama HTTP server."""
    chosen_model = model or config.OLLAMA_MODEL
    url = f"{config.OLLAMA_BASE_URL}/api/generate"

    payload = {
        "model": chosen_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},  # Very low temperature = strict factual accuracy
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()


async def check_ollama() -> dict[str, Any]:
    """Check if Ollama is running and return available local models."""
    url = f"{config.OLLAMA_BASE_URL}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            return {"online": True, "models": models}
    except Exception as exc:
        return {"online": False, "models": [], "error": str(exc)}


async def answer_question(
    question: str,
    top_k: int = config.TOP_K,
    model: str | None = None,
    source_filter: str | None = None,
) -> dict[str, Any]:
    """Full Hybrid RAG pipeline: retrieve (Vector+BM25) -> build prompt -> ask Ollama."""
    chunks = retrieve_context(question=question, top_k=top_k, source_filter=source_filter)
    if not chunks:
        return {
            "answer": "No documents are indexed yet. Upload a PDF or TXT file first.",
            "model": model or config.OLLAMA_MODEL,
            "retrieval_mode": "hybrid (vector + bm25)",
            "sources": [],
        }

    prompt = build_prompt(question, chunks)
    answer = await call_ollama(prompt, model=model)

    return {
        "answer": answer,
        "model": model or config.OLLAMA_MODEL,
        "retrieval_mode": "hybrid (vector + bm25)",
        "sources": chunks,
    }
