"""
Naive RAG Pipeline: A linear, non-agentic baseline implementation.
Flow: User Query -> Dense Retrieval -> Prompt Stuffing -> Direct Answer.
Zero routing, zero decomposition, zero self-correction.
"""
from pathlib import Path
from typing import Any, Dict, Optional

from .ingestion import NaiveIngestion
from .retriever import DocumentRetriever
from .generator import NaiveGenerator
from ..storage.chroma_store import ChromaStore


class NaiveRAGPipeline:
    """Baseline non-agentic RAG pipeline for comparative evaluation against Slate's Agentic Pipeline."""

    def __init__(self, project_id: str = "default", store: Optional[ChromaStore] = None):
        self.project_id = project_id
        self.store = store or ChromaStore()
        self.ingestion = NaiveIngestion(store=self.store)
        self.retriever = DocumentRetriever(store=self.store)
        self.generator = NaiveGenerator()

    def ingest_file(self, file_path: str | Path, project_id: Optional[str] = None) -> Dict[str, Any]:
        """Simple text extraction and direct vector insertion."""
        pid = project_id or self.project_id
        return self.ingestion.ingest_file(project_id=pid, file_path=file_path)

    def ingest_text(self, text: str, source_name: str = "raw_text", project_id: Optional[str] = None) -> Dict[str, Any]:
        """Simple text chunking and vector insertion."""
        pid = project_id or self.project_id
        return self.ingestion.ingest_text(project_id=pid, text=text, source_name=source_name)

    def query(self, query_text: str, top_k: int = 4, project_id: Optional[str] = None) -> Dict[str, Any]:
        """Simple linear retrieval and direct completion without CRAG or verification."""
        pid = project_id or self.project_id
        context_obj = self.retriever.retrieve(project_id=pid, query=query_text, top_k=top_k)
        context_str = context_obj.format_context_prompt()
        gen_res = self.generator.generate(query=query_text, context=context_str)

        return {
            "project_id": pid,
            "query": query_text,
            "answer": gen_res["answer"],
            "citations": context_obj.to_citations(),
            "context": context_str,
            "pipeline_type": "naive_linear",
        }

    def answer_query(
        self,
        project_id: str,
        query: str,
        top_k: int = 4,
        grade_response: bool = False,
        chat_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Uniform interface matching SlatePipeline.answer_query for benchmark evaluation."""
        return self.query(query_text=query, top_k=top_k, project_id=project_id)
