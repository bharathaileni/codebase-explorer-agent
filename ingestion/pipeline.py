"""
pipeline.py — Full Ingestion Pipeline
======================================
Orchestrates: Clone -> Discover -> Chunk -> Embed -> Store
Single entry point for indexing a GitHub repository.
"""

import os
import sys
import time

from ingestion.clone import clone_repo, extract_repo_name
from ingestion.chunker import chunk_repository
from ingestion.embedder import store_in_chromadb


def ingest_repository(github_url: str, force_reclone: bool = False) -> dict:
    """
    Full ingestion pipeline for a GitHub repository.
    
    Args:
        github_url: GitHub repository URL
        force_reclone: Whether to delete and re-clone
    
    Returns:
        Dict with stats: repo_path, repo_name, num_files, num_chunks, collection_name
    """
    start_time = time.time()

    # Step 1: Clone
    print("=" * 60)
    print("PHASE 1: CLONING REPOSITORY")
    print("=" * 60)
    repo_path = clone_repo(github_url, force_reclone)
    repo_name = extract_repo_name(github_url)

    # Step 2: Chunk
    print()
    print("=" * 60)
    print("PHASE 2: CHUNKING CODE FILES")
    print("=" * 60)
    chunks = chunk_repository(repo_path)

    if not chunks:
        print("[PIPELINE] No chunks generated! Check if the repo has supported files.")
        return {
            "repo_path": repo_path,
            "repo_name": repo_name,
            "num_files": 0,
            "num_chunks": 0,
            "collection_name": None,
            "duration_sec": time.time() - start_time,
        }

    # Step 3: Embed & Store
    print()
    print("=" * 60)
    print("PHASE 3: GENERATING EMBEDDINGS & STORING IN CHROMADB")
    print("=" * 60)
    # Use a safe collection name (ChromaDB restrictions: 3-63 chars, alphanumeric + underscores)
    safe_col_name = repo_name.replace("/", "_").replace("-", "_").replace(".", "_")
    # Ensure it starts with a letter and is within limits
    if not safe_col_name[0].isalpha():
        safe_col_name = "repo_" + safe_col_name
    safe_col_name = safe_col_name[:63]

    collection = store_in_chromadb(chunks, collection_name=safe_col_name)

    duration = time.time() - start_time
    print()
    print("=" * 60)
    print(f"INGESTION COMPLETE!")
    print(f"  Repository:  {repo_name}")
    print(f"  Chunks:      {len(chunks)}")
    print(f"  Vectors:     {collection.count()}")
    print(f"  Duration:    {duration:.1f}s")
    print("=" * 60)

    return {
        "repo_path": repo_path,
        "repo_name": repo_name,
        "num_files": len(set(c["metadata"]["filepath"] for c in chunks)),
        "num_chunks": len(chunks),
        "collection_name": safe_col_name,
        "duration_sec": duration,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m ingestion.pipeline <github_url>")
        sys.exit(1)
    ingest_repository(sys.argv[1])
