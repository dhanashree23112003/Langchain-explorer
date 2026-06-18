# pipeline.py — full retrieval pipeline: HyDE → hybrid search → rerank → fetch parents.
# Returns contexts (full parent text) and citations (metadata for each top chunk).

import os
from supabase import create_client
from backend.retrieval.hyde import generate_hypothetical_answer
from backend.retrieval.search import hybrid_search
from backend.retrieval.reranker import rerank
from dotenv import load_dotenv

load_dotenv()
_supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))


def fetch_parent(parent_id: str) -> str:
    """Fetch the full parent chunk text for rich context window."""
    try:
        result = (
            _supabase.table("parent_chunks")
            .select("content")
            .eq("id", parent_id)
            .single()
            .execute()
        )
        return result.data["content"]
    except Exception as e:
        print(f"  [pipeline] Failed to fetch parent {parent_id}: {e}")
        return ""


def retrieve(query: str) -> dict:
    """Full retrieval pipeline:
    1. HyDE: expand query into a hypothetical detailed answer
    2. Hybrid search: dense (pgvector) + sparse (BM25) merged with RRF
    3. Rerank: cross-encoder scores top 20 candidates, returns top 5
    4. Fetch parents: get full file/doc context for each top chunk
    Returns dict with contexts, citations, and the hyde_answer for debugging."""
    print(f"[retrieve] Query: {query[:80]}")

    # step 1: HyDE
    hyde_answer = generate_hypothetical_answer(query)
    print(f"[retrieve] HyDE answer generated ({len(hyde_answer)} chars)")

    # step 2: hybrid search
    child_chunks = hybrid_search(query, hyde_answer)
    print(f"[retrieve] Hybrid search returned {len(child_chunks)} candidates")

    if not child_chunks:
        return {"contexts": [], "citations": [], "hyde_answer": hyde_answer}

    # step 3: rerank
    top_chunks = rerank(query, child_chunks, top_k=5)
    print(f"[retrieve] Reranked to {len(top_chunks)} top chunks")

    # step 4: fetch parent for each top chunk
    contexts = []
    citations = []
    for chunk in top_chunks:
        parent_content = fetch_parent(chunk["parent_id"])
        if parent_content:
            contexts.append(parent_content)
        citations.append(
            {
                "file_path": chunk.get("file_path"),
                "function_name": chunk.get("function_name"),
                "source_type": chunk.get("source_type"),
                "preview": chunk["content"][:200],
            }
        )

    return {
        "contexts": contexts,
        "citations": citations,
        "hyde_answer": hyde_answer,
    }
