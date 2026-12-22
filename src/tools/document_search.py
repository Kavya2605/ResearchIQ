"""Document search tool backed by hybrid retrieval when a real ChromaStore is used."""
from typing import Any

from src.retrieval.chroma_store import ChromaStore
from src.retrieval.hybrid_retriever import HybridRetriever


class DocumentSearchTool:
    def __init__(
        self,
        store: ChromaStore | None = None,
        use_hybrid: bool = True,
        rrf_k: int = 60,
        candidate_multiplier: int = 4,
    ):
        self.store = store or ChromaStore()
        self.hybrid_retriever = None

        # Keep compatibility with lightweight test doubles and existing custom
        # stores that only expose search(). Real ChromaStore instances expose
        # collection and receive the hybrid BM25 + dense path by default.
        if use_hybrid and hasattr(self.store, "collection"):
            self.hybrid_retriever = HybridRetriever(
                self.store,
                rrf_k=rrf_k,
                candidate_multiplier=candidate_multiplier,
            )

    def refresh_index(self) -> int:
        """Refresh BM25 after ingestion; returns indexed chunk count."""
        if self.hybrid_retriever is None:
            return 0
        return self.hybrid_retriever.refresh()

    def search(self, question: str, top_k: int = 5) -> dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        if self.hybrid_retriever is not None:
            results = self.hybrid_retriever.search(question, top_k=top_k)
            retrieval_mode = "hybrid_bm25_dense_rrf"
        else:
            results = self.store.search(query=question, top_k=top_k)
            retrieval_mode = "dense"

        return {
            "query": question,
            "source": "documents",
            "result_count": len(results),
            "status": "success" if results else "no_results",
            "retrieval_mode": retrieval_mode,
            "evidence": results,
        }
