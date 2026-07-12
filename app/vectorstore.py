"""ChromaDB vector store wrapper.

Uses Chroma's built-in ONNX embedding model (all-MiniLM-L6-v2),
so no external embedding API or GPU is required — everything
runs locally and for free.
"""

import hashlib
from pathlib import Path

import chromadb

from app import config
from app.ingestion import Chunk


class VectorStore:
    def __init__(self, persist_dir: str | None = None, collection: str | None = None):
        persist_dir = persist_dir or config.CHROMA_DIR
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection or config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Upsert chunks; ids are content-derived so re-ingesting is idempotent."""
        if not chunks:
            return 0
        ids, documents, metadatas = [], [], []
        for chunk in chunks:
            digest = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]
            source = chunk.metadata.get("source", "unknown")
            ids.append(f"{source}:{chunk.metadata.get('page', 0)}:{digest}")
            documents.append(chunk.text)
            metadatas.append(chunk.metadata)
        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        """Semantic search; returns chunks with metadata and similarity score."""
        top_k = top_k or config.RETRIEVAL_TOP_K
        if self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, self._collection.count()),
        )
        hits = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                {
                    "text": text,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page"),
                    "score": round(1 - distance, 4),
                }
            )
        return hits

    def list_sources(self) -> list[dict]:
        """Distinct ingested documents with their chunk counts."""
        data = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in data["metadatas"]:
            source = meta.get("source", "unknown")
            counts[source] = counts.get(source, 0) + 1
        return [
            {"source": source, "chunks": count}
            for source, count in sorted(counts.items())
        ]

    def count(self) -> int:
        return self._collection.count()
