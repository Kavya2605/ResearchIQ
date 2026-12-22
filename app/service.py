from functools import lru_cache

from src.agents.graph import run_research
from src.agents.retrieval import MultiSourceRetriever
from src.agents.router import SourceRouter
from src.retrieval.chroma_store import ChromaStore
from src.tools.document_search import DocumentSearchTool
from src.tools.web_search import TavilyWebSearch


@lru_cache(maxsize=1)
def get_retriever():
    store = ChromaStore()
    document_tool = DocumentSearchTool(store=store)
    web_tool = TavilyWebSearch()

    router = SourceRouter(
        available_sources=["documents", "web"]
    )

    return MultiSourceRetriever(
        document_tool=document_tool,
        web_tool=web_tool,
        router=router,
    )


def execute_research(question: str) -> dict:
    return run_research(
        question,
        custom_retriever=get_retriever(),
    )