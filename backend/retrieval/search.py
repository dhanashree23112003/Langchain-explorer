# search.py — hybrid search combining dense (pgvector) and sparse (BM25) retrieval,
# merged via Reciprocal Rank Fusion. Dense search uses HyDE-rewritten query for
# better semantic recall; sparse search uses the original query for exact-term matching.

import os
from supabase import create_client
from rank_bm25 import BM25Okapi
from backend.ingest.embedder import embed
from dotenv import load_dotenv

load_dotenv()
_supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))


def dense_search(query_embedding: list[float], top_k: int = 20) -> list[dict]:
    """Semantic similarity search via pgvector cosine distance."""
    try:
        result = _supabase.rpc(
            "match_chunks",
            {"query_embedding": query_embedding, "match_count": top_k},
        ).execute()
        return result.data or []
    except Exception as e:
        print(f"  [search] Dense search error: {e}")
        return []


def sparse_search(query: str, all_chunks: list[dict], top_k: int = 20) -> list[dict]:
    """BM25 keyword search over a candidate set of chunks."""
    if not all_chunks:
        return []
    tokenized = [c["content"].lower().split() for c in all_chunks]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [all_chunks[i] for i in top_indices]


def reciprocal_rank_fusion(
    dense_results: list[dict], sparse_results: list[dict], k: int = 60
) -> list[dict]:
    """Merge dense and sparse result lists using RRF.
    Documents that rank high in both lists get a combined boost."""
    scores: dict[str, float] = {}
    all_docs: dict[str, dict] = {}

    for rank, doc in enumerate(dense_results):
        doc_id = doc["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        all_docs[doc_id] = doc

    for rank, doc in enumerate(sparse_results):
        doc_id = doc["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        all_docs[doc_id] = doc

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [all_docs[doc_id] for doc_id in sorted_ids[:20]]


def hybrid_search(query: str, hyde_answer: str) -> list[dict]:
    """Full hybrid search: HyDE embedding for dense, original query for BM25, merged via RRF."""
    hyde_embedding = embed(hyde_answer)
    dense_results = dense_search(hyde_embedding, top_k=20)

    # fetch a candidate pool for BM25 — include all fields needed by pipeline.py
    try:
        all_chunks_resp = (
            _supabase.table("child_chunks")
            .select("id,content,parent_id,source_type,file_path,function_name")
            .limit(500)
            .execute()
        )
        all_chunks = all_chunks_resp.data or []
    except Exception as e:
        print(f"  [search] Failed to fetch chunks for BM25: {e}")
        all_chunks = []

    sparse_results = sparse_search(query, all_chunks, top_k=20)
    return reciprocal_rank_fusion(dense_results, sparse_results)
