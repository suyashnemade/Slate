"""
Naive Dense Vector Retriever Stub.
Single-pass cosine similarity search with zero query decomposition, no CRAG, and no reranking.
"""
from typing import Any, Dict, List


class NaiveRetriever:
    """Standard vector retriever without reranking or multi-hop decomposition."""

    def __init__(self, project_id: str = "default"):
        self.project_id = project_id

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Single-shot vector similarity search."""
        raise NotImplementedError("Baseline naive retriever stub.")
