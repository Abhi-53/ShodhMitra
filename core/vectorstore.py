"""ChromaDB vector store. Embeddings use Chroma's built-in all-MiniLM-L6-v2
(ONNX, runs locally on CPU, free, no API tokens)."""
from __future__ import annotations

import threading

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from core.config import CHROMA_DIR

_lock = threading.Lock()
_client = None
_embed = None


def _get():
    global _client, _embed
    with _lock:
        if _client is None:
            _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            _embed = DefaultEmbeddingFunction()
    return _client, _embed


def embed(texts: list[str]) -> list[list[float]]:
    _, fn = _get()
    return [list(map(float, v)) for v in fn(texts)]


def collection(project_id: int):
    client, fn = _get()
    return client.get_or_create_collection(
        name=f"project_{project_id}", embedding_function=fn, metadata={"hnsw:space": "cosine"}
    )


def add_chunks(project_id: int, paper_id: int, chunks: list[dict]) -> int:
    if not chunks:
        return 0
    col = collection(project_id)
    ids = [f"p{paper_id}_c{i}" for i in range(len(chunks))]
    col.upsert(
        ids=ids,
        documents=[c["text"] for c in chunks],
        metadatas=[{"paper_id": paper_id, "page": c["page"]} for c in chunks],
    )
    return len(ids)


def search(project_id: int, text: str, k: int = 6, paper_id: int | None = None) -> list[dict]:
    col = collection(project_id)
    if col.count() == 0:
        return []
    where = {"paper_id": paper_id} if paper_id is not None else None
    res = col.query(query_texts=[text], n_results=min(k, col.count()), where=where)
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append({"text": doc, "paper_id": meta["paper_id"], "page": meta["page"],
                    "similarity": 1 - float(dist)})
    return out


def delete_paper(project_id: int, paper_id: int) -> None:
    collection(project_id).delete(where={"paper_id": paper_id})
