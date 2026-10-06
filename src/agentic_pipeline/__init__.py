"""
Agentic Pipeline Package for Slate.
Houses all LangGraph state machines, multi-agent subgraphs, CRAG feedback loops, and self-reflection nodes.
"""

from .tools import (
    search_text_chunks,
    query_table_sql,
    search_figures,
    create_react_tools,
    CallableStructuredTool,
)


def __getattr__(name: str):
    if name == "QueryGraph":
        from ..graphs.query.graph import QueryGraph
        return QueryGraph
    if name == "QueryState":
        from ..graphs.query.graph import QueryState
        return QueryState
    if name == "IngestionGraph":
        from ..graphs.ingestion.graph import IngestionGraph
        return IngestionGraph
    if name == "IngestionState":
        from ..graphs.ingestion.graph import IngestionState
        return IngestionState
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    "QueryGraph",
    "QueryState",
    "IngestionGraph",
    "IngestionState",
    "search_text_chunks",
    "query_table_sql",
    "search_figures",
    "create_react_tools",
    "CallableStructuredTool",
]
