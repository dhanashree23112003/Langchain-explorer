# loader.py — clones the LangChain repo and enumerates files and git commits for ingestion

import subprocess
import os
from pathlib import Path

# Python source paths — scoped to core LangChain logic
INCLUDE_PATHS = [
    "libs/langchain/langchain/chains",
    "libs/langchain/langchain/agents",
    "libs/langchain/langchain/schema",
    "libs/langchain/langchain/callbacks",
    "libs/langchain/tests/unit_tests",
    "libs/langchain/langchain_classic",
    "libs/core/langchain_core",
]

# Markdown doc paths — actual paths present in the shallow clone
DOC_PATHS = [
    "libs/core",
    "libs/langchain",
    "libs/text-splitters",
    "libs/langchain_v1",
]


def clone_langchain(target_dir: str = "./langchain_repo") -> str:
    """Clone the LangChain repo with limited depth to keep it fast and small.
    Uses DEVNULL for stdin to avoid pipe issues on Windows."""
    if not os.path.exists(target_dir):
        print(f"Cloning LangChain repo into {target_dir} ...")
        subprocess.run(
            [
                "git", "clone",
                "--depth=500",
                "https://github.com/langchain-ai/langchain",
                target_dir,
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        print("Clone complete.")
    else:
        print(f"Repo already exists at {target_dir}, skipping clone.")
    return target_dir


def get_python_files(repo_path: str) -> list[Path]:
    """Return all .py files under the included paths only."""
    files = []
    for include_path in INCLUDE_PATHS:
        full_path = Path(repo_path) / include_path
        if full_path.exists():
            for f in full_path.rglob("*.py"):
                files.append(f)
    print(f"Found {len(files)} Python files to ingest.")
    return files


def get_doc_files(repo_path: str) -> list[Path]:
    """Return all .md files under DOC_PATHS."""
    files = []
    for doc_path in DOC_PATHS:
        full_path = Path(repo_path) / doc_path
        if full_path.exists():
            for f in full_path.rglob("*.md"):
                files.append(f)
    print(f"Found {len(files)} Markdown files to ingest.")
    return files


def get_git_commits(repo_path: str, since: str = "2023-01-01") -> list[str]:
    """Extract git commit history as structured text chunks.
    Each commit becomes one ingestion unit."""
    print(f"Extracting git commits since {since} ...")
    result = subprocess.run(
        [
            "git", "log",
            f"--since={since}",
            "--pretty=format:HASH: %H | DATE: %ad | AUTHOR: %an | MSG: %s\nBODY: %b\n---",
            "--date=short",
            "--stat",
        ],
        cwd=repo_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        stdin=subprocess.DEVNULL,
    )
    raw = result.stdout or ""
    commits = raw.split("---\n")
    cleaned = [c.strip() for c in commits if c.strip()]
    print(f"Found {len(cleaned)} commits.")
    return cleaned
