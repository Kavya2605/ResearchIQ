
import os
import time
from typing import Any

import requests
from dotenv import load_dotenv
from tavily import TavilyClient


load_dotenv()


class TavilyWebSearch:
    def __init__(
        self,
        api_key: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        max_results: int | None = None,
        client: Any | None = None,
    ):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        self.timeout = timeout or float(
            os.getenv("TAVILY_TIMEOUT", "15")
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("TAVILY_MAX_RETRIES", "1"))
        )
        self.max_results = max_results or int(
            os.getenv("TAVILY_MAX_RESULTS", "5")
        )

        if self.timeout <= 0:
            raise ValueError("Timeout must be positive.")

        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        if self.max_results < 1:
            raise ValueError("max_results must be at least 1.")

        self.client = client

        if self.client is None and self.api_key:
            self.client = TavilyClient(api_key=self.api_key)

    def _normalize_results(
        self,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        evidence = []

        for item in results:
            content = str(item.get("content") or "").strip()
            url = str(item.get("url") or "").strip()

            if not content or not url:
                continue

            evidence.append({
                "content": content,
                "source_type": "web",
                "source_id": url,
                "source_name": item.get("title") or url,
                "title": item.get("title"),
                "url": url,
                "score": item.get("score"),
                "metadata": {
                    "published_date": item.get("published_date"),
                    "source": item.get("source"),
                },
            })

        return evidence

    def search(self, query: str) -> dict[str, Any]:

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if self.client is None:
            return {
                "query": query,
                "source": "web",
                "status": "unavailable",
                "result_count": 0,
                "evidence": [],
                "error": "Tavily API key is not configured.",
            }

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.search(
                    query=query.strip(),
                    search_depth="basic",
                    max_results=self.max_results,
                    include_answer=False,
                    timeout=self.timeout,
                )

                evidence = self._normalize_results(
                    response.get("results", [])
                )

                return {
                    "query": query,
                    "source": "web",
                    "status": "success" if evidence else "no_results",
                    "result_count": len(evidence),
                    "evidence": evidence,
                    "error": None,
                }

            except (
                TimeoutError,
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
            ) as exc:

                if attempt < self.max_retries:
                    time.sleep(0.5 * (2 ** attempt))
                    continue

                return {
                    "query": query,
                    "source": "web",
                    "status": "error",
                    "result_count": 0,
                    "evidence": [],
                    "error": f"Web search failed after retries: {type(exc).__name__}",
                }

            except Exception as exc:
                return {
                    "query": query,
                    "source": "web",
                    "status": "error",
                    "result_count": 0,
                    "evidence": [],
                    "error": f"Web search failed: {type(exc).__name__}",
                }

        return {
            "query": query,
            "source": "web",
            "status": "error",
            "result_count": 0,
            "evidence": [],
            "error": "Web search failed.",
        }
