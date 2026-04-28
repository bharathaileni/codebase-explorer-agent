"""
tools.py — Agent Tools
=======================
The 4 tools the agent uses to explore a codebase:
  1. semantic_search — Query ChromaDB for relevant code chunks
  2. read_file       — Read a specific file from the cloned repo
  3. list_files      — List the directory structure of the repo
  4. grep_code       — Regex search across the codebase
"""

import os
import re
from ingestion.embedder import get_collection


# ============================================================
# TOOL 1: SEMANTIC SEARCH
# ============================================================

def semantic_search(query: str, collection_name: str, n_results: int = 8) -> str:
    """
    Search the indexed codebase for code semantically similar to the query.
    ChromaDB handles embedding internally via its ONNX model.
    """
    try:
        collection = get_collection(collection_name)

        results = collection.query(
            query_texts=[query],  # ChromaDB auto-embeds the query
            n_results=min(n_results, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        if not results["documents"][0]:
            return "No results found for the given query."

        output_parts = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            similarity = 1 - dist  # cosine distance -> similarity
            output_parts.append(
                f"--- Result {i+1} (similarity: {similarity:.3f}) ---\n"
                f"File: {meta.get('filepath', 'unknown')}\n"
                f"Lines: {meta.get('start_line', '?')}-{meta.get('end_line', '?')}\n"
                f"Name: {meta.get('name', 'unknown')} ({meta.get('type', 'unknown')})\n"
                f"Language: {meta.get('language', 'unknown')}\n"
                f"Code:\n```\n{doc}\n```\n"
            )

        return "\n".join(output_parts)

    except Exception as e:
        return f"Error performing semantic search: {e}"


# ============================================================
# TOOL 2: READ FILE
# ============================================================

def read_file(filepath: str, repo_path: str, start_line: int = None, end_line: int = None) -> str:
    """
    Read a specific file from the cloned repository.
    
    Args:
        filepath: Relative path to the file (e.g., 'src/main.py')
        repo_path: Absolute path to the cloned repo
        start_line: Optional start line (1-indexed)
        end_line: Optional end line (1-indexed, inclusive)
    
    Returns:
        File contents with line numbers
    """
    full_path = os.path.join(repo_path, filepath.replace("/", os.sep))

    if not os.path.isfile(full_path):
        return f"Error: File not found: {filepath}"

    try:
        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception as e:
        return f"Error reading file: {e}"

    total_lines = len(lines)

    # Apply line range filter
    if start_line is not None and end_line is not None:
        start_idx = max(0, start_line - 1)
        end_idx = min(total_lines, end_line)
        lines = lines[start_idx:end_idx]
        line_offset = start_idx
    else:
        line_offset = 0
        # Truncate if too long
        if total_lines > 200:
            lines = lines[:200]
            lines.append(f"\n... (truncated, {total_lines - 200} more lines)\n")

    # Add line numbers
    numbered_lines = []
    for i, line in enumerate(lines):
        line_num = line_offset + i + 1
        numbered_lines.append(f"{line_num:>4} | {line.rstrip()}")

    header = f"File: {filepath} ({total_lines} total lines)"
    if start_line and end_line:
        header += f" [showing lines {start_line}-{end_line}]"

    return header + "\n" + "\n".join(numbered_lines)


# ============================================================
# TOOL 3: LIST FILES
# ============================================================

def list_files(repo_path: str, directory: str = "") -> str:
    """
    List the directory structure of the repository.
    
    Args:
        repo_path: Absolute path to the cloned repo
        directory: Optional subdirectory to list (relative to repo root)
    
    Returns:
        Tree-like directory listing
    """
    from config import IGNORE_DIRS

    target = os.path.join(repo_path, directory) if directory else repo_path

    if not os.path.isdir(target):
        return f"Error: Directory not found: {directory}"

    tree_lines = []
    prefix_base = directory or "."

    for root, dirs, files in os.walk(target):
        # Filter ignored dirs
        dirs[:] = sorted([d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")])

        level = root.replace(target, "").count(os.sep)
        if level > 3:  # Max depth of 4 levels
            dirs.clear()
            continue

        indent = "  " * level
        rel_dir = os.path.relpath(root, target)
        dir_name = os.path.basename(root) if rel_dir != "." else prefix_base
        tree_lines.append(f"{indent}{dir_name}/")

        # List files
        sub_indent = "  " * (level + 1)
        for fname in sorted(files)[:50]:  # Cap at 50 files per directory
            size = os.path.getsize(os.path.join(root, fname))
            if size > 1024 * 1024:
                size_str = f"{size / (1024*1024):.1f}MB"
            elif size > 1024:
                size_str = f"{size / 1024:.1f}KB"
            else:
                size_str = f"{size}B"
            tree_lines.append(f"{sub_indent}{fname} ({size_str})")

    if not tree_lines:
        return "Empty directory"

    return "\n".join(tree_lines)


# ============================================================
# TOOL 4: GREP CODE
# ============================================================

def grep_code(pattern: str, repo_path: str, file_extension: str = None) -> str:
    """
    Search for a regex pattern across the codebase.
    
    Args:
        pattern: Regex pattern to search for
        repo_path: Absolute path to the cloned repo
        file_extension: Optional filter (e.g., '.py', '.js')
    
    Returns:
        Matching lines with file paths and line numbers
    """
    from config import IGNORE_DIRS, SUPPORTED_EXTENSIONS

    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        return f"Invalid regex pattern: {e}"

    matches = []
    max_matches = 30

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]

        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            if file_extension and ext != file_extension:
                continue

            fpath = os.path.join(root, fname)
            rel_path = os.path.relpath(fpath, repo_path).replace("\\", "/")

            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    for line_num, line in enumerate(f, 1):
                        if regex.search(line):
                            matches.append(f"{rel_path}:{line_num}: {line.rstrip()}")
                            if len(matches) >= max_matches:
                                matches.append(f"... (capped at {max_matches} results)")
                                return "\n".join(matches)
            except Exception:
                continue

    if not matches:
        return f"No matches found for pattern: {pattern}"

    return "\n".join(matches)


# ============================================================
# TOOL DESCRIPTIONS (for the LLM agent)
# ============================================================

TOOL_DESCRIPTIONS = {
    "semantic_search": {
        "name": "semantic_search",
        "description": (
            "Search the codebase using natural language. Use this to find code related to a concept, "
            "feature, or pattern. Example queries: 'authentication logic', 'database connection setup', "
            "'error handling patterns'."
        ),
        "parameters": {
            "query": "Natural language description of what you're looking for",
            "n_results": "(optional) Number of results, default 8",
        }
    },
    "read_file": {
        "name": "read_file",
        "description": (
            "Read the contents of a specific file. Use this when you know which file to look at, "
            "or to get more context around code found via search."
        ),
        "parameters": {
            "filepath": "Relative path to the file (e.g., 'src/main.py')",
            "start_line": "(optional) Start line number",
            "end_line": "(optional) End line number",
        }
    },
    "list_files": {
        "name": "list_files",
        "description": (
            "List the directory structure of the repository. Use this to understand project layout "
            "and find relevant files."
        ),
        "parameters": {
            "directory": "(optional) Subdirectory to list. Leave empty for repo root.",
        }
    },
    "grep_code": {
        "name": "grep_code",
        "description": (
            "Search for exact text or regex patterns across all files. Use this to find specific "
            "function calls, variable names, imports, or string literals."
        ),
        "parameters": {
            "pattern": "Regex pattern to search for",
            "file_extension": "(optional) Filter by extension, e.g. '.py'",
        }
    },
}
