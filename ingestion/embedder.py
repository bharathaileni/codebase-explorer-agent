"""
embedder.py — ChromaDB-Managed Embeddings
==========================================
Lets ChromaDB handle embeddings internally using its default
embedding function (ONNX runtime — very lightweight, no PyTorch).

No API calls, no heavy model downloads, minimal CPU load.
"""

import chromadb
from chromadb.utils import embedding_functions
from config import CHROMA_DB_PATH, CHROMA_COLLECTION

# Use ChromaDB's default embedding function (ONNX-based all-MiniLM-L6-v2)
# This is ~10x lighter than PyTorch sentence-transformers
_ef = embedding_functions.DefaultEmbeddingFunction()


def embed_query(query: str) -> list[float]:
    """Generate embedding for a single query string."""
    return _ef([query])[0]


def store_in_chromadb(chunks: list[dict], collection_name: str = None) -> chromadb.Collection:
    """
    Store chunked code in ChromaDB.
    ChromaDB auto-generates embeddings using its lightweight ONNX model.
    """
    col_name = collection_name or CHROMA_COLLECTION

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # Delete existing collection if it exists (fresh index)
    try:
        client.delete_collection(name=col_name)
        print(f"[DB] Deleted existing collection '{col_name}'", flush=True)
    except Exception:
        pass

    # Create collection WITH the embedding function
    collection = client.get_or_create_collection(
        name=col_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=_ef,
    )

    # Prepare data
    texts = [chunk["content"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    # Convert metadata values to ChromaDB-compatible types
    clean_metadatas = []
    for meta in metadatas:
        clean_meta = {}
        for k, v in meta.items():
            clean_meta[k] = str(v) if not isinstance(v, (str, int, float, bool)) else v
        clean_metadatas.append(clean_meta)

    # Store in ChromaDB — it generates embeddings automatically
    print(f"[EMBED] Indexing {len(texts)} chunks (ChromaDB auto-embeds via ONNX)...", flush=True)

    batch_size = 200
    for i in range(0, len(chunks), batch_size):
        end = min(i + batch_size, len(chunks))
        collection.add(
            ids=ids[i:end],
            documents=texts[i:end],
            metadatas=clean_metadatas[i:end],
        )
        print(f"  [DB] Stored {end}/{len(chunks)} chunks", flush=True)

    print(f"[DB] Done! Collection '{col_name}' has {collection.count()} vectors", flush=True)
    return collection


def get_collection(collection_name: str = None) -> chromadb.Collection:
    """Get an existing ChromaDB collection with its embedding function."""
    col_name = collection_name or CHROMA_COLLECTION
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_collection(name=col_name, embedding_function=_ef)
