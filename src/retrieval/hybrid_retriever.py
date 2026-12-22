"""Lightweight BM25 + Chroma dense hybrid retrieval with RRF fusion.

The BM25 corpus is loaded from the existing Chroma collection, so both
retrievers use the same chunk IDs, content, and metadata. No extra package
or second document corpus is required.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(str(text or ""))]


class BM25Index:
    """Small in-memory BM25 index built from Chroma's stored chunks."""

    def __init__(self, records: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1.")
        self.k1 = k1
        self.b = b
        self.records = []
        self.term_frequencies = []
        self.document_frequencies = Counter()
        self.lengths = []

        for record in records:
            content = str(record.get("content", "")).strip()
            chunk_id = str(record.get("source_id", "")).strip()
            if not content or not chunk_id:
                continue
            terms = _tokens(content)
            frequencies = Counter(terms)
            self.records.append({**record, "content": content, "source_id": chunk_id})
            self.term_frequencies.append(frequencies)
            self.lengths.append(len(terms))
            self.document_frequencies.update(frequencies.keys())

        self.document_count = len(self.records)
        self.average_length = (
            sum(self.lengths) / self.document_count if self.document_count else 0.0
        )

    @classmethod
    def from_chroma_collection(
        cls, collection: Any, batch_size: int = 500
    ) -> "BM25Index":
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        records = []
        offset = 0
        while True:
            batch = collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )
            ids = batch.get("ids") or []
            docs = batch.get("documents") or []
            metas = batch.get("metadatas") or []
            if not ids:
                break

            for index, chunk_id in enumerate(ids):
                content = docs[index] if index < len(docs) else ""
                metadata = metas[index] if index < len(metas) and metas[index] else {}
                records.append({
                    "content": content or "",
                    "source_type": "documents",
                    "source_id": str(chunk_id),
                    "source_name": metadata.get("source_name", "Unknown document"),
                    "page": metadata.get("page"),
                    "url": metadata.get("url"),
                    "metadata": metadata,
                })

            offset += len(ids)
            if len(ids) < batch_size:
                break

        return cls(records)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not self.document_count:
            return []

        query_terms = set(_tokens(query))
        if not query_terms:
            return []

        n = self.document_count
        scored = []
        for index, frequencies in enumerate(self.term_frequencies):
            score = 0.0
            doc_length = self.lengths[index]
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = self.document_frequencies[term]
                # BM25+ style positive IDF avoids negative scores for common terms.
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * doc_length / max(self.average_length, 1e-9)
                )
                score += idf * (frequency * (self.k1 + 1.0)) / denominator

            if score > 0:
                scored.append((score, index))

        scored.sort(key=lambda item: (-item[0], self.records[item[1]]["source_id"]))
        results = []
        for score, index in scored[:top_k]:
            results.append({**self.records[index], "bm25_score": round(score, 6)})
        return results


class HybridRetriever:
    """Fuse Chroma dense retrieval and BM25 rankings using reciprocal rank fusion."""

    def __init__(
        self,
        store: Any,
        rrf_k: int = 60,
        candidate_multiplier: int = 4,
        bm25_batch_size: int = 500,
    ):
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be at least 1.")
        if not hasattr(store, "collection"):
            raise ValueError("HybridRetriever requires a ChromaStore with a collection.")
        self.store = store
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier
        self.bm25_batch_size = bm25_batch_size
        self.bm25 = BM25Index.from_chroma_collection(
            store.collection, batch_size=bm25_batch_size
        )

    def refresh(self) -> int:
        """Reload the BM25 snapshot after new chunks are ingested."""
        self.bm25 = BM25Index.from_chroma_collection(
            self.store.collection, batch_size=self.bm25_batch_size
        )
        return self.bm25.document_count

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        candidate_k = max(top_k, top_k * self.candidate_multiplier)
        dense_results = self.store.search(query, top_k=candidate_k)
        lexical_results = self.bm25.search(query, top_k=candidate_k)

        fused: dict[str, dict[str, Any]] = {}
        for rank, item in enumerate(dense_results, start=1):
            chunk_id = str(item.get("source_id", ""))
            if not chunk_id:
                continue
            entry = fused.setdefault(chunk_id, dict(item))
            entry["dense_rank"] = rank
            entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (
                self.rrf_k + rank
            )

        for rank, item in enumerate(lexical_results, start=1):
            chunk_id = str(item.get("source_id", ""))
            if not chunk_id:
                continue
            entry = fused.setdefault(chunk_id, dict(item))
            # Prefer the dense result's metadata/content when both found the chunk.
            if "dense_rank" in entry:
                for key in ("content", "source_type", "source_name", "page", "url", "metadata"):
                    if key in item and not entry.get(key):
                        entry[key] = item[key]
            entry["bm25_rank"] = rank
            entry["bm25_score"] = item.get("bm25_score")
            entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (
                self.rrf_k + rank
            )

        ranked = sorted(
            fused.values(),
            key=lambda item: (-item.get("rrf_score", 0.0), item.get("source_id", "")),
        )
        return ranked[:top_k]
