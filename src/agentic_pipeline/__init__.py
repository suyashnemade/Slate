"""
Agentic Pipeline Package for Slate.
Encapsulates multimodal LangGraph state machines, ReAct tools, and unified pipeline.
"""
from .retrieval.tools import (
    search_text_chunks,
    query_table_sql,
    search_figures,
    create_react_tools,
    CallableStructuredTool,
)
from .pipeline import SlatePipeline
from .ingestion.ingestion_graph import IngestionGraph, build_ingestion_graph
from .retrieval.retrieval_graph import QueryGraph, build_query_graph
from .retrieval.chat_model import SlateChatModel, get_chat_model

__all__ = [
    "SlatePipeline",
    "IngestionGraph",
    "build_ingestion_graph",
    "QueryGraph",
    "build_query_graph",
    "SlateChatModel",
    "get_chat_model",
    "search_text_chunks",
    "query_table_sql",
    "search_figures",
    "create_react_tools",
    "CallableStructuredTool",
]
