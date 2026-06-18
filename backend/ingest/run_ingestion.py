# run_ingestion.py — orchestrates the full ingestion pipeline:
# clone → chunk → embed → store
# Flags: --test (3 files only), --skip-code (skip already-ingested code files)

import sys
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.ingest.loader import clone_langchain, get_python_files, get_doc_files, get_git_commits
from backend.ingest.chunker import extract_functions, chunk_markdown
from backend.ingest.embedder import embed
from backend.ingest.store import store_chunk

TEST_MODE = "--test" in sys.argv
SKIP_CODE = "--skip-code" in sys.argv


def run() -> None:
    """Run the full ingestion pipeline.
    --test: limit code to 3 files and skip docs/commits.
    --skip-code: skip code files (for resuming after a partial run)."""
    repo_path = clone_langchain(target_dir="./langchain_repo")

    # ── Code files ──────────────────────────────────────────────────────────
    code_chunks = 0
    if SKIP_CODE:
        print("\n=== Skipping code files (--skip-code) ===")
    else:
        print("\n=== Ingesting code files ===")
        py_files = get_python_files(repo_path)
        if TEST_MODE:
            py_files = py_files[:3]
            print(f"TEST MODE: limiting to {len(py_files)} files")

        for file_path in tqdm(py_files, desc="Code files"):
            try:
                functions = extract_functions(str(file_path))
                if not functions:
                    continue
                full_file = Path(file_path).read_text(errors="ignore")
                for fn in functions:
                    child_embedding = embed(fn["content"])
                    store_chunk(
                        child_content=fn["content"],
                        child_embedding=child_embedding,
                        parent_content=full_file,
                        metadata={
                            "source_type": "code",
                            "file_path": str(file_path),
                            "function_name": fn["function_name"],
                        },
                    )
                    code_chunks += 1
            except Exception as e:
                print(f"\n  Skipping {file_path}: {e}")

        print(f"Code chunks stored: {code_chunks}")

    if TEST_MODE:
        print("\nTest mode complete. Check Supabase for rows, then re-run without --test.")
        return

    # ── Doc files ────────────────────────────────────────────────────────────
    print("\n=== Ingesting docs ===")
    doc_files = get_doc_files(repo_path)
    doc_chunks = 0
    for file_path in tqdm(doc_files, desc="Doc files"):
        try:
            sections = chunk_markdown(str(file_path))
            full_doc = Path(file_path).read_text(errors="ignore")
            for section in sections:
                child_embedding = embed(section["content"])
                store_chunk(
                    child_content=section["content"],
                    child_embedding=child_embedding,
                    parent_content=full_doc,
                    metadata={
                        "source_type": "doc",
                        "file_path": str(file_path),
                        "section_title": section.get("section_title"),
                    },
                )
                doc_chunks += 1
        except Exception as e:
            print(f"\n  Skipping {file_path}: {e}")

    print(f"Doc chunks stored: {doc_chunks}")

    # ── Git commits ──────────────────────────────────────────────────────────
    print("\n=== Ingesting git commits ===")
    commits = get_git_commits(repo_path)
    commit_chunks = 0
    for commit_text in tqdm(commits, desc="Commits"):
        try:
            child_embedding = embed(commit_text)
            store_chunk(
                child_content=commit_text,
                child_embedding=child_embedding,
                parent_content=commit_text,
                metadata={"source_type": "commit"},
            )
            commit_chunks += 1
        except Exception as e:
            print(f"\n  Skipping commit: {e}")

    print(f"Commit chunks stored: {commit_chunks}")
    print(f"\nDone! Total chunks stored: {code_chunks + doc_chunks + commit_chunks}")


if __name__ == "__main__":
    run()
