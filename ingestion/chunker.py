"""
chunker.py — Intelligent Code Chunking
=======================================
Splits source files into meaningful chunks:
  - Python: Uses built-in `ast` module for function/class extraction
  - Other languages: Regex-based heuristic splitting by function/class boundaries
  - Fallback: Line-based splitting for unrecognized patterns

Each chunk carries metadata: filename, line numbers, language, function/class name.
"""

import os
import ast
import re
from pathlib import Path
from config import (
    SUPPORTED_EXTENSIONS, IGNORE_DIRS, IGNORE_FILES,
    MAX_CHUNK_CHARS, MIN_CHUNK_CHARS,
)


def discover_files(repo_path: str) -> list[str]:
    """
    Walk the repo and return all supported source files,
    skipping ignored directories and files.
    """
    source_files = []
    for root, dirs, files in os.walk(repo_path):
        # Filter out ignored directories in-place (prevents os.walk from descending)
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")]

        for fname in files:
            if fname in IGNORE_FILES:
                continue
            ext = Path(fname).suffix.lower()
            if ext in SUPPORTED_EXTENSIONS:
                source_files.append(os.path.join(root, fname))

    return source_files


def _detect_language(filepath: str) -> str:
    """Detect programming language from file extension."""
    ext_map = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".jsx": "javascript", ".tsx": "typescript", ".java": "java",
        ".go": "go", ".rs": "rust", ".cpp": "cpp", ".c": "c",
        ".h": "c", ".hpp": "cpp", ".sql": "sql", ".rb": "ruby",
        ".php": "php", ".swift": "swift", ".kt": "kotlin",
        ".css": "css", ".html": "html", ".vue": "vue",
        ".svelte": "svelte", ".json": "json", ".yaml": "yaml",
        ".yml": "yaml", ".toml": "toml", ".md": "markdown",
        ".txt": "text", ".sh": "shell", ".bat": "batch",
        ".ps1": "powershell",
    }
    ext = Path(filepath).suffix.lower()
    return ext_map.get(ext, "unknown")


# ============================================================
# PYTHON AST-BASED CHUNKING (high quality)
# ============================================================

def _chunk_python_ast(source: str, filepath: str, rel_path: str) -> list[dict]:
    """
    Use Python's built-in ast module to extract functions and classes
    with accurate line numbers and names.
    """
    chunks = []
    lines = source.splitlines(keepends=True)

    try:
        tree = ast.parse(source, filename=filepath)
    except SyntaxError:
        # Fall back to line-based chunking if file has syntax errors
        return _chunk_by_lines(source, rel_path, "python")

    # Collect top-level and nested definitions
    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.append(node)

    if not nodes:
        # No functions/classes — treat whole file as one chunk
        return _chunk_by_lines(source, rel_path, "python")

    # Sort by line number
    nodes.sort(key=lambda n: n.lineno)

    # Extract module-level docstring / imports as a separate "module" chunk
    first_def_line = nodes[0].lineno
    if first_def_line > 1:
        header = "".join(lines[:first_def_line - 1]).strip()
        if len(header) >= MIN_CHUNK_CHARS:
            chunks.append({
                "content": header,
                "metadata": {
                    "filepath": rel_path,
                    "start_line": 1,
                    "end_line": first_def_line - 1,
                    "language": "python",
                    "name": "<module-header>",
                    "type": "module",
                }
            })

    for node in nodes:
        start = node.lineno
        end = node.end_lineno or node.lineno
        chunk_text = "".join(lines[start - 1:end]).strip()

        if len(chunk_text) < MIN_CHUNK_CHARS:
            continue

        # If chunk is too large, split it further by lines
        if len(chunk_text) > MAX_CHUNK_CHARS:
            sub_chunks = _split_large_chunk(chunk_text, rel_path, "python",
                                            node.name, start)
            chunks.extend(sub_chunks)
        else:
            node_type = "class" if isinstance(node, ast.ClassDef) else "function"
            chunks.append({
                "content": chunk_text,
                "metadata": {
                    "filepath": rel_path,
                    "start_line": start,
                    "end_line": end,
                    "language": "python",
                    "name": node.name,
                    "type": node_type,
                }
            })

    return chunks


# ============================================================
# REGEX-BASED CHUNKING (JS, TS, Java, Go, etc.)
# ============================================================

# Patterns that match function/class definitions in various languages
_BOUNDARY_PATTERNS = {
    "javascript": re.compile(
        r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+|const\s+\w+\s*=\s*(?:async\s+)?(?:\([^)]*\)|[^=])\s*=>)",
        re.MULTILINE
    ),
    "typescript": re.compile(
        r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+|(?:const|let)\s+\w+\s*[:=])",
        re.MULTILINE
    ),
    "java": re.compile(
        r"^(?:\s*)(?:public|private|protected|static|\s)*(?:class|interface|enum|void|int|String|boolean|long|double|float)\s+\w+",
        re.MULTILINE
    ),
    "go": re.compile(r"^(?:func\s+(?:\([^)]+\)\s+)?\w+|type\s+\w+\s+struct)", re.MULTILINE),
    "rust": re.compile(r"^(?:pub\s+)?(?:fn\s+\w+|struct\s+\w+|impl\s+\w+|enum\s+\w+|trait\s+\w+)", re.MULTILINE),
    "ruby": re.compile(r"^(?:class\s+\w+|module\s+\w+|def\s+\w+)", re.MULTILINE),
    "php": re.compile(r"^(?:class\s+\w+|function\s+\w+|public\s+function\s+\w+)", re.MULTILINE),
}


def _chunk_by_boundaries(source: str, rel_path: str, language: str) -> list[dict]:
    """Split source code by function/class boundaries using regex."""
    pattern = _BOUNDARY_PATTERNS.get(language)
    if not pattern:
        return _chunk_by_lines(source, rel_path, language)

    matches = list(pattern.finditer(source))
    if not matches:
        return _chunk_by_lines(source, rel_path, language)

    chunks = []
    lines = source.splitlines(keepends=True)

    # Header before first match
    first_pos = matches[0].start()
    if first_pos > 0:
        header = source[:first_pos].strip()
        if len(header) >= MIN_CHUNK_CHARS:
            header_end_line = source[:first_pos].count("\n")
            chunks.append({
                "content": header,
                "metadata": {
                    "filepath": rel_path,
                    "start_line": 1,
                    "end_line": max(1, header_end_line),
                    "language": language,
                    "name": "<header>",
                    "type": "module",
                }
            })

    for i, match in enumerate(matches):
        start_pos = match.start()
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(source)
        chunk_text = source[start_pos:end_pos].strip()

        if len(chunk_text) < MIN_CHUNK_CHARS:
            continue

        start_line = source[:start_pos].count("\n") + 1
        end_line = source[:end_pos].count("\n") + 1

        # Extract name from the match
        name_match = re.search(r"(?:function|class|def|func|type|struct|impl|enum|trait|const|let|var)\s+(\w+)", match.group())
        name = name_match.group(1) if name_match else "<anonymous>"

        if len(chunk_text) > MAX_CHUNK_CHARS:
            sub_chunks = _split_large_chunk(chunk_text, rel_path, language, name, start_line)
            chunks.extend(sub_chunks)
        else:
            chunks.append({
                "content": chunk_text,
                "metadata": {
                    "filepath": rel_path,
                    "start_line": start_line,
                    "end_line": end_line,
                    "language": language,
                    "name": name,
                    "type": "function",
                }
            })

    return chunks


# ============================================================
# FALLBACK: LINE-BASED CHUNKING
# ============================================================

def _chunk_by_lines(source: str, rel_path: str, language: str) -> list[dict]:
    """Simple fallback — split by MAX_CHUNK_CHARS into sequential chunks."""
    if len(source.strip()) < MIN_CHUNK_CHARS:
        return []

    if len(source) <= MAX_CHUNK_CHARS:
        total_lines = source.count("\n") + 1
        return [{
            "content": source.strip(),
            "metadata": {
                "filepath": rel_path,
                "start_line": 1,
                "end_line": total_lines,
                "language": language,
                "name": "<file>",
                "type": "file",
            }
        }]

    return _split_large_chunk(source, rel_path, language, "<file>", 1)


def _split_large_chunk(text: str, rel_path: str, language: str,
                        name: str, start_line: int) -> list[dict]:
    """Split a large chunk into smaller pieces at line boundaries."""
    lines = text.splitlines(keepends=True)
    chunks = []
    current_chunk = []
    current_len = 0
    chunk_start = start_line
    part = 1

    for i, line in enumerate(lines):
        current_chunk.append(line)
        current_len += len(line)

        if current_len >= MAX_CHUNK_CHARS:
            chunk_text = "".join(current_chunk).strip()
            if len(chunk_text) >= MIN_CHUNK_CHARS:
                chunks.append({
                    "content": chunk_text,
                    "metadata": {
                        "filepath": rel_path,
                        "start_line": chunk_start,
                        "end_line": chunk_start + len(current_chunk) - 1,
                        "language": language,
                        "name": f"{name} (part {part})",
                        "type": "chunk",
                    }
                })
                part += 1
            chunk_start += len(current_chunk)
            current_chunk = []
            current_len = 0

    # Remaining lines
    if current_chunk:
        chunk_text = "".join(current_chunk).strip()
        if len(chunk_text) >= MIN_CHUNK_CHARS:
            chunks.append({
                "content": chunk_text,
                "metadata": {
                    "filepath": rel_path,
                    "start_line": chunk_start,
                    "end_line": chunk_start + len(current_chunk) - 1,
                    "language": language,
                    "name": f"{name} (part {part})",
                    "type": "chunk",
                }
            })

    return chunks


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def chunk_file(filepath: str, repo_path: str) -> list[dict]:
    """
    Read a source file and split it into intelligent chunks.
    
    Returns a list of dicts, each with:
      - content: the code text
      - metadata: filepath, start_line, end_line, language, name, type
    """
    rel_path = os.path.relpath(filepath, repo_path).replace("\\", "/")
    language = _detect_language(filepath)

    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            source = f.read()
    except Exception as e:
        print(f"[CHUNKER] Skipping {rel_path}: {e}")
        return []

    if len(source.strip()) < MIN_CHUNK_CHARS:
        return []

    # Route to the best chunking strategy
    if language == "python":
        return _chunk_python_ast(source, filepath, rel_path)
    elif language in _BOUNDARY_PATTERNS:
        return _chunk_by_boundaries(source, rel_path, language)
    else:
        return _chunk_by_lines(source, rel_path, language)


def chunk_repository(repo_path: str) -> list[dict]:
    """
    Chunk an entire repository.
    Returns a flat list of all chunks from all files.
    """
    files = discover_files(repo_path)
    print(f"[CHUNKER] Found {len(files)} source files")

    all_chunks = []
    for i, fpath in enumerate(files):
        chunks = chunk_file(fpath, repo_path)
        all_chunks.extend(chunks)
        if (i + 1) % 50 == 0:
            print(f"[CHUNKER] Processed {i + 1}/{len(files)} files ({len(all_chunks)} chunks so far)")

    print(f"[CHUNKER] Done! {len(all_chunks)} total chunks from {len(files)} files")
    return all_chunks
