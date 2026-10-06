"""
Naive Baseline RAG Pipeline Package.
Serves as an architectural baseline representing traditional linear RAG (Embed -> Cosine Search -> Prompt -> Generate)
without agentic routing, CRAG loops, decomposition, or verification.
"""

from .pipeline import NaiveRAGPipeline

__all__ = ["NaiveRAGPipeline"]
