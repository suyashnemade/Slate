"""
Naive RAG Pipeline: A linear, non-agentic baseline implementation.
Flow: User Query -> Dense Retrieval -> Prompt Stuffing -> Direct Answer.
Zero routing, zero decomposition, zero self-correction.
"""
from typing import Any, Dict, List, Optional
from pathlib import Path


class NaiveRAGPipeline:
    """Baseline non-agentic RAG pipeline for comparative evaluation against Slate's Agentic Pipeline."""

    def __init__(self, project_id: str = "default"):
        self.project_id = project_id

    def ingest(self, file_path: str | Path) -> Dict[str, Any]:
        """Simple text extraction and direct vector insertion."""
        raise NotImplementedError("Baseline naive ingestion stub.")

    def query(self, query_text: str, top_k: int = 4) -> Dict[str, Any]:
        """Simple linear retrieval and direct completion without CRAG or verification."""
        raise NotImplementedError("Baseline naive query stub.")
