"""
Naive Generator Stub.
Direct completion prompt injection without LLM-as-judge verification or coordinate provenance.
"""
from typing import Any, Dict


class NaiveGenerator:
    """Standard LLM generator that directly answers using stuffed context without verification."""

    def __init__(self, model_name: str = "default"):
        self.model_name = model_name

    def generate(self, query: str, context: str) -> Dict[str, Any]:
        """Direct completion generation."""
        raise NotImplementedError("Baseline naive generator stub.")
