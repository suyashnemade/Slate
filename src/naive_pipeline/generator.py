"""
Naive Generator: Direct single-prompt answer completion without verification.
"""
from typing import Any, Dict, Optional
from langchain_core.messages import HumanMessage, SystemMessage


class NaiveGenerator:
    """Standard LLM generator that directly answers using stuffed context without verification."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name

    def generate(self, query: str, context: str) -> Dict[str, Any]:
        """Direct completion generation."""
        from ..agentic_pipeline.retrieval.chat_model import get_chat_model

        llm = get_chat_model()
        system_prompt = (
            "You are a helpful assistant. Answer the user question based on the provided context.\n"
            f"Context:\n{context}\n"
        )
        try:
            res = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=query)])
            answer = res.content if hasattr(res, "content") else str(res)
        except Exception as e:
            answer = f"Error generating response: {e}"

        return {"answer": answer, "context": context}
