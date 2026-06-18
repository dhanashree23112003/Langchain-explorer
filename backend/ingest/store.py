# store.py — persists parent and child chunks to Supabase pgvector

import os
import uuid
import time
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

_supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY"),
)


def store_chunk(
    child_content: str,
    child_embedding: list[float],
    parent_content: str,
    metadata: dict,
) -> str:
    """Insert a parent chunk (full context) and a child chunk (small searchable unit).
    Returns the parent_id UUID. Logs and continues on any insert failure."""
    parent_id = str(uuid.uuid4())

    try:
        _supabase.table("parent_chunks").insert(
            {
                "id": parent_id,
                "content": parent_content,
                "source_type": metadata.get("source_type"),
                "file_path": metadata.get("file_path"),
                "metadata": metadata,
            }
        ).execute()
    except Exception as e:
        print(f"  [store] parent insert failed: {e}")
        return parent_id

    try:
        _supabase.table("child_chunks").insert(
            {
                "parent_id": parent_id,
                "content": child_content,
                "embedding": child_embedding,
                "source_type": metadata.get("source_type"),
                "file_path": metadata.get("file_path"),
                "function_name": metadata.get("function_name"),
                "commit_hash": metadata.get("commit_hash"),
                "author": metadata.get("author"),
                "date": metadata.get("date"),
            }
        ).execute()
    except Exception as e:
        print(f"  [store] child insert failed: {e}")

    return parent_id
