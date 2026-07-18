"""
Embedding + vector storage layer.

Deliberately uses `fastembed` instead of `sentence-transformers`: fastembed
runs ONNX-exported models via onnxruntime, so there's no ~2GB torch
dependency just to embed text. This keeps install size and inference
latency small — a reasonable production choice for a retrieval service
that doesn't need to train anything, only embed.

Chroma is used as the vector store, running embedded/persistent (a local
on-disk SQLite-backed store) — no separate DB server to stand up, which
keeps a student project deployable on a single free-tier container.
"""

import os
import threading
import chromadb
from fastembed import TextEmbedding

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 384-dim, ~130MB, strong for its size
COLLECTION_NAME = "documents"

_lock = threading.Lock()
_embedder = None
_client = None
_collection = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                _embedder = TextEmbedding(model_name=EMBED_MODEL_NAME)
    return _embedder


def _get_collection(persist_dir: str):
    global _client, _collection
    if _collection is None:
        with _lock:
            if _collection is None:
                os.makedirs(persist_dir, exist_ok=True)
                _client = chromadb.PersistentClient(path=persist_dir)
                _collection = _client.get_or_create_collection(
                    name=COLLECTION_NAME,
                    metadata={"hnsw:space": "cosine"},
                )
    return _collection


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    embedder = _get_embedder()
    return [vec.tolist() for vec in embedder.embed(texts)]


def add_chunks(persist_dir: str, doc_id: str, doc_name: str, chunks: list[str]) -> int:
    if not chunks:
        return 0
    collection = _get_collection(persist_dir)
    vectors = embed_texts(chunks)
    ids = [f"{doc_id}::{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id, "doc_name": doc_name, "chunk_index": i} for i in range(len(chunks))]
    collection.add(ids=ids, embeddings=vectors, documents=chunks, metadatas=metadatas)
    return len(chunks)


def query(persist_dir: str, question: str, top_k: int = 4) -> list[dict]:
    collection = _get_collection(persist_dir)
    if collection.count() == 0:
        return []
    q_vec = embed_texts([question])[0]
    result = collection.query(query_embeddings=[q_vec], n_results=min(top_k, collection.count()))

    hits = []
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        # Chroma returns cosine *distance*; convert to a 0-1 similarity score for the UI.
        similarity = max(0.0, 1.0 - dist / 2.0)
        hits.append({
            "text": doc,
            "doc_name": meta["doc_name"],
            "doc_id": meta["doc_id"],
            "chunk_index": meta["chunk_index"],
            "score": round(similarity, 4),
        })
    return hits


def list_documents(persist_dir: str) -> list[dict]:
    collection = _get_collection(persist_dir)
    if collection.count() == 0:
        return []
    all_meta = collection.get()["metadatas"]
    seen = {}
    for m in all_meta:
        d = seen.setdefault(m["doc_id"], {"doc_id": m["doc_id"], "doc_name": m["doc_name"], "chunks": 0})
        d["chunks"] += 1
    return list(seen.values())


def delete_document(persist_dir: str, doc_id: str) -> None:
    collection = _get_collection(persist_dir)
    collection.delete(where={"doc_id": doc_id})
