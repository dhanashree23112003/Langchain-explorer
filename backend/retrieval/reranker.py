# reranker.py — cross-encoder reranking using a local model (no API, no cost).
# Scores each (query, chunk) pair directly for relevance — much more accurate than
# vector similarity alone.

from sentence_transformers import CrossEncoder

# Downloads ~80MB once, then runs locally forever
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """Rerank chunks by direct query-document relevance scoring.
    Falls back to the top-k chunks as-is if reranker produces no results."""
    if not chunks:
        return []

    pairs = [(query, chunk["content"]) for chunk in chunks]
    scores = _reranker.predict(pairs)

    scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    result = [chunk for chunk, _ in scored[:top_k]]

    # fallback: if reranker returned nothing meaningful, use first top_k directly
    if not result:
        return chunks[:top_k]

    return result
