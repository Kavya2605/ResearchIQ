import pytest

from src.retrieval.hybrid_retriever import BM25Index, HybridRetriever
from src.tools.document_search import DocumentSearchTool


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows

    def get(self, limit, offset, include):
        batch = self.rows[offset: offset + limit]
        return {
            "ids": [row["id"] for row in batch],
            "documents": [row["content"] for row in batch],
            "metadatas": [row["metadata"] for row in batch],
        }


class FakeStore:
    def __init__(self, rows, dense_ids=None):
        self.collection = FakeCollection(rows)
        self.rows = rows
        self.dense_ids = dense_ids or [row["id"] for row in rows]

    def search(self, query, top_k=5):
        by_id = {row["id"]: row for row in self.rows}
        results = []
        for chunk_id in self.dense_ids[:top_k]:
            row = by_id[chunk_id]
            results.append({
                "content": row["content"],
                "source_type": "documents",
                "source_id": chunk_id,
                "source_name": row["metadata"].get("source_name", "Unknown"),
                "page": row["metadata"].get("page"),
                "url": None,
                "distance": 0.2,
                "metadata": row["metadata"],
            })
        return results


@pytest.fixture
def rows():
    return [
        {
            "id": "crop-1",
            "content": "The Gradient Boosting model achieved a mean absolute error MAE of 0.37 tonnes per hectare in the synthetic crop yield experiment.",
            "metadata": {"source_name": "Crop_Yield_Project_Notes.txt", "page": 1},
        },
        {
            "id": "crop-2",
            "content": "The experiment used rice and wheat records and requires validation on unseen districts and seasons.",
            "metadata": {"source_name": "Crop_Yield_Project_Notes.txt", "page": 2},
        },
        {
            "id": "rag-1",
            "content": "Retrieval augmented generation combines parametric memory with a non parametric dense vector index.",
            "metadata": {"source_name": "Retrieval_Augmented_Generation.pdf", "page": 3},
        },
    ]


def test_bm25_retrieves_exact_numeric_fact(rows):
    index = BM25Index([
        {
            "content": row["content"],
            "source_id": row["id"],
            "source_name": row["metadata"]["source_name"],
            "metadata": row["metadata"],
        }
        for row in rows
    ])
    results = index.search("Gradient Boosting MAE 0.37", top_k=2)
    assert results
    assert results[0]["source_id"] == "crop-1"
    assert "0.37" in results[0]["content"]


def test_bm25_uses_chroma_collection_as_single_corpus(rows):
    index = BM25Index.from_chroma_collection(FakeCollection(rows), batch_size=2)
    assert index.document_count == 3
    result = index.search("non parametric dense vector index", top_k=1)
    assert result[0]["source_id"] == "rag-1"
    assert result[0]["source_name"] == "Retrieval_Augmented_Generation.pdf"


def test_hybrid_rrf_merges_dense_and_keyword_results(rows):
    store = FakeStore(rows, dense_ids=["rag-1", "crop-2"])
    retriever = HybridRetriever(store, candidate_multiplier=3)
    results = retriever.search("Gradient Boosting MAE 0.37", top_k=3)
    ids = [item["source_id"] for item in results]
    assert "crop-1" in ids
    assert len(ids) == len(set(ids))
    assert all("rrf_score" in item for item in results)


def test_hybrid_preserves_citation_metadata(rows):
    retriever = HybridRetriever(FakeStore(rows))
    results = retriever.search("Gradient Boosting MAE 0.37", top_k=3)
    crop = next(item for item in results if item["source_id"] == "crop-1")
    assert crop["source_name"] == "Crop_Yield_Project_Notes.txt"
    assert crop["page"] == 1
    assert crop["source_type"] == "documents"


def test_document_search_tool_uses_hybrid_for_chroma_like_store(rows):
    tool = DocumentSearchTool(store=FakeStore(rows))
    result = tool.search("Gradient Boosting MAE 0.37", top_k=2)
    assert result["retrieval_mode"] == "hybrid_bm25_dense_rrf"
    assert result["result_count"] == 2
    assert any("0.37" in item["content"] for item in result["evidence"])


def test_document_search_tool_keeps_dense_compatibility_for_custom_store():
    class SearchOnlyStore:
        def search(self, query, top_k=5):
            return [{"source_id": "x", "content": "some content"}]

    tool = DocumentSearchTool(store=SearchOnlyStore())
    result = tool.search("some content")
    assert result["retrieval_mode"] == "dense"
    assert result["result_count"] == 1


def test_refresh_reloads_bm25_snapshot(rows):
    store = FakeStore(rows[:2])
    retriever = HybridRetriever(store)
    assert retriever.bm25.document_count == 2
    store.collection.rows.append(rows[2])
    assert retriever.refresh() == 3
