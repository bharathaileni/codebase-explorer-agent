"""
clone.py — Repository Cloning
==============================
Clones a GitHub repository locally for indexing.
Uses GitPython for reliable git operations.
"""

import os
import re
import shutil
from pathlib import Path
from config import REPOS_DIR


def extract_repo_name(github_url: str) -> str:
    """Extract 'owner/repo' from a GitHub URL."""
    # Handle: https://github.com/owner/repo.git
    # Handle: https://github.com/owner/repo
    # Handle: git@github.com:owner/repo.git
    match = re.search(r"github\.com[/:](.+?)(?:\.git)?$", github_url.strip().rstrip("/"))
    if match:
        return match.group(1)
    raise ValueError(f"Could not parse GitHub URL: {github_url}")


def clone_repo(github_url: str, force_reclone: bool = False) -> str:
    """
    Clone a GitHub repository into the repos/ directory.
    
    Args:
        github_url: Full GitHub URL (https or SSH)
        force_reclone: If True, delete existing clone and re-clone
    
    Returns:
        Absolute path to the cloned repository
    """
    import git  # lazy import — only needed when cloning

    repo_name = extract_repo_name(github_url)
    # Use a flat name like "owner__repo" to avoid nested dirs
    safe_name = repo_name.replace("/", "__")
    repo_path = os.path.abspath(os.path.join(REPOS_DIR, safe_name))

    if os.path.exists(repo_path):
        if force_reclone:
            print(f"[CLONE] Removing existing clone: {repo_path}")
            shutil.rmtree(repo_path, ignore_errors=True)
        else:
            print(f"[CLONE] Repository already cloned: {repo_path}")
            return repo_path

    os.makedirs(REPOS_DIR, exist_ok=True)
    print(f"[CLONE] Cloning {github_url} -> {repo_path}")
    git.Repo.clone_from(github_url, repo_path, depth=1)  # Shallow clone for speed
    print(f"[CLONE] Done! Cloned to {repo_path}")
    return repo_path
