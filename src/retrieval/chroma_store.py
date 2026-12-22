
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
)


class ChromaStore:
    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str = "researchiq_documents",
        embedding_model: str | None = None,
    ):
        self.persist_directory = persist_directory or os.getenv(
            "CHROMA_PERSIST_DIR", "data/chroma"
        )
        self.embedding_model = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
        )

        Path(self.persist_directory).mkdir(
            parents=True, exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=self.persist_directory
        )

        self.embedding_function = SentenceTransformerEmbeddingFunction(
            model_name=self.embedding_model
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> int:
        if not chunks:
            return 0

        ids = []
        documents = []
        metadatas = []

        for index, chunk in enumerate(chunks):
            content = str(chunk.get("content", "")).strip()
            if not content:
                continue

            chunk_id = str(
                chunk.get("id") or f"chunk_{index}"
            )

            metadata = {
                key: value
                for key, value in chunk.get("metadata", {}).items()
                if value is not None
                and isinstance(value, (str, int, float, bool))
            }

            ids.append(chunk_id)
            documents.append(content)
            metadatas.append(metadata)

        if not ids:
            return 0

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

        return len(ids)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        result = self.collection.query(
            query_texts=[query.strip()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        evidence = []

        for chunk_id, content, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            evidence.append({
                "content": content,
                "source_type": "documents",
                "source_id": chunk_id,
                "source_name": metadata.get("source_name", "Unknown document"),
                "page": metadata.get("page"),
                "url": metadata.get("url"),
                "distance": distance,
                "metadata": metadata,
            })

        return evidence
