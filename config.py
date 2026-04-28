"""
config.py — Centralized Configuration
======================================
All API keys, model settings, and paths managed here.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- Embedding Settings ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Local sentence-transformers (~23MB, fast on CPU)
EMBEDDING_DIM = 384

# --- ChromaDB Settings ---
CHROMA_DB_PATH = "./chroma_db"
CHROMA_COLLECTION = "codebase"

# --- LLM Settings ---
GEMINI_MODEL = "gemini-2.0-flash"
GROQ_MODEL = "llama-3.3-70b-versatile"  # Higher TPM limit than 8b-instant

# --- Repo Cloning ---
REPOS_DIR = "./repos"

# --- File Filters ---
SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java",
    ".go", ".rs", ".cpp", ".c", ".h", ".hpp",
    ".sql", ".rb", ".php", ".swift", ".kt",
    ".css", ".html", ".vue", ".svelte",
    ".json", ".yaml", ".yml", ".toml",
    ".md", ".txt", ".sh", ".bat", ".ps1",
}

IGNORE_DIRS = {
    "node_modules", ".git", "__pycache__", ".venv", "venv",
    "dist", "build", ".next", ".nuxt", "target", "bin", "obj",
    ".idea", ".vscode", "vendor", ".tox", ".pytest_cache",
    "egg-info", ".eggs", "coverage", ".nyc_output",
}

IGNORE_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "Pipfile.lock", "poetry.lock", "composer.lock",
    "Cargo.lock", "Gemfile.lock",
}

# --- Chunking ---
MAX_CHUNK_CHARS = 2000   # Max characters per chunk
MIN_CHUNK_CHARS = 50     # Skip tiny chunks
