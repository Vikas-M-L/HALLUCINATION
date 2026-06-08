"""
Stage 3B — Retriever
Retrieves supporting passages for a claim using:
  1. Local FAISS vector index (if available)
  2. Wikipedia API  (sentence-chunked for better NLI precision)
  3. Web search via SerpAPI (optional)

Returns a list of passage dicts with source metadata.
"""

import os
import re
from typing import List, Dict

import wikipedia
import numpy as np
from sentence_transformers import SentenceTransformer

import config

_embedder     = None
_faiss_index  = None
_faiss_passages = []


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def _load_faiss_index():
    global _faiss_index, _faiss_passages
    if _faiss_index is not None:
        return
    index_file    = config.FAISS_INDEX_PATH + ".index"
    passages_file = config.FAISS_INDEX_PATH + ".passages.npy"
    if os.path.exists(index_file) and os.path.exists(passages_file):
        import faiss
        _faiss_index    = faiss.read_index(index_file)
        _faiss_passages = np.load(passages_file, allow_pickle=True).tolist()


def _retrieve_faiss(claim: str, k: int) -> List[Dict]:
    _load_faiss_index()
    if _faiss_index is None:
        return []
    embedder  = _get_embedder()
    query_vec = embedder.encode([claim], convert_to_numpy=True).astype(np.float32)
    # Normalize for cosine similarity (index was built with IndexFlatIP on normalized vecs)
    norms = np.linalg.norm(query_vec, axis=1, keepdims=True)
    if norms[0, 0] > 0:
        query_vec = query_vec / norms
    distances, indices = _faiss_index.search(query_vec, k)
    results = []
    for sim, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(_faiss_passages):
            continue
        passage = _faiss_passages[idx]
        results.append({
            "text":   passage.get("text", ""),
            "source": passage.get("source", "local"),
            "url":    passage.get("url", ""),
            "date":   passage.get("date", ""),
            "score":  float(max(sim, 0.0)),  # cosine similarity in [0, 1]
        })
    return results


def _shorten_query(claim: str) -> str:
    """
    Strip verbs/connectives; keep nouns & proper nouns for a tighter Wikipedia search.
    Falls back to first 8 words of the claim.
    """
    # Remove common filler words to get a tighter search query
    stopwords = {"the","a","an","is","was","were","be","been","being","have","has",
                 "had","do","does","did","for","of","and","or","but","in","on","at",
                 "to","from","by","with","as","his","her","their","its","that","this"}
    words = [w for w in claim.split() if w.lower().rstrip(".,?!") not in stopwords]
    query = " ".join(words[:8])
    return query if query else " ".join(claim.split()[:6])


def _chunk_text(text: str, max_chars: int = 400) -> List[str]:
    """Split text into sentence-sized chunks for focused NLI scoring."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(current) + len(sent) <= max_chars:
            current = (current + " " + sent).strip()
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]


def _retrieve_wikipedia(claim: str, k: int) -> List[Dict]:
    results = []
    query = _shorten_query(claim)
    try:
        search_results = wikipedia.search(query, results=k + 2)
        for title in search_results[:k]:
            try:
                page    = wikipedia.page(title, auto_suggest=False)
                # Use full summary (up to 3000 chars) for better coverage
                content = page.summary[:3000]
                # Return individual sentence-chunks as separate passages
                chunks  = _chunk_text(content, max_chars=350)
                for chunk in chunks:
                    results.append({
                        "text":   chunk,
                        "source": "wikipedia",
                        "url":    page.url,
                        "date":   "",
                        "score":  0.5,
                    })
            except Exception:
                continue
    except Exception:
        pass
    return results


def _retrieve_web(claim: str, k: int) -> List[Dict]:
    if not config.USE_WEB_SEARCH or not config.SERPAPI_KEY:
        return []
    try:
        from serpapi import GoogleSearch
        params = {"q": claim, "num": k, "api_key": config.SERPAPI_KEY}
        search  = GoogleSearch(params)
        organic = search.get_dict().get("organic_results", [])
        results = []
        for item in organic[:k]:
            results.append({
                "text":   item.get("snippet", ""),
                "source": "web",
                "url":    item.get("link", ""),
                "date":   item.get("date", ""),
                "score":  0.4,
            })
        return results
    except Exception:
        return []


def retrieve(claim: str, k: int = None) -> List[Dict]:
    """
    Retrieve top-k supporting passages for a claim from all available sources.
    Wikipedia results are sentence-chunked; deduplication is by (url, text snippet).
    """
    k = k or config.RETRIEVAL_TOP_K
    passages = []
    passages.extend(_retrieve_faiss(claim, k))
    passages.extend(_retrieve_wikipedia(claim, k * 3))   # more chunks, filtered below
    passages.extend(_retrieve_web(claim, k))

    # Deduplicate by text snippet (first 80 chars)
    seen, deduped = set(), []
    for p in passages:
        key = p.get("text", "")[:80]
        if key not in seen:
            seen.add(key)
            deduped.append(p)

    deduped.sort(key=lambda x: x["score"], reverse=True)

    # Re-rank by semantic similarity to the claim
    if len(deduped) > k:
        embedder   = _get_embedder()
        claim_vec  = embedder.encode([claim], convert_to_numpy=True)
        texts      = [p["text"] for p in deduped]
        text_vecs  = embedder.encode(texts, convert_to_numpy=True)
        from numpy.linalg import norm
        sims = (text_vecs @ claim_vec.T).flatten() / (
            norm(text_vecs, axis=1) * norm(claim_vec) + 1e-8
        )
        for i, p in enumerate(deduped):
            p["score"] = float(sims[i])
        deduped.sort(key=lambda x: x["score"], reverse=True)

    return deduped[:k]
