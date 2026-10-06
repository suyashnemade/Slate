"""
Typed tools for the ReAct agent loop in Slate.

Provides three Pydantic-validated tools:
1. search_text_chunks: Dense ChromaDB search re-scored with BGE Cross-Encoder reranker.
2. query_table_sql: Safe, read-only SQL execution against SQLite TableStore.
3. search_figures: Visual metadata and caption search against ImageStore.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from ..config import settings
from ..storage.chroma_store import ChromaStore
from ..storage.reranker import BGEReranker
from ..storage.table_store import TableStore
from ..storage.image_store import ImageStore

logger = logging.getLogger(__name__)


class CallableStructuredTool(StructuredTool):
    """
    Subclass of StructuredTool that allows direct Python invocation
    (e.g., `tool(query="...")`) alongside standard LangChain `.invoke(...)` and `.run(...)`.
    """

    def __call__(self, *args, **kwargs) -> Any:
        if self.func is not None:
            return self.func(*args, **kwargs)
        if args and not kwargs and len(args) == 1 and isinstance(args[0], dict):
            return self.invoke(args[0])
        return self.invoke(kwargs)


# ============================================================================
# Tool 1: search_text_chunks
# ============================================================================

class SearchTextChunksInput(BaseModel):
    query: str = Field(
        description="The semantic search query used to find relevant document text passages."
    )
    top_k: int = Field(
        default=4,
        description="The maximum number of top matching document chunks to return."
    )
    project_id: str = Field(
        default="default",
        description="The project identifier for document retrieval."
    )


def execute_search_text_chunks(
    query: str,
    top_k: int = 4,
    project_id: str = "default",
    chroma_store: Optional[ChromaStore] = None,
    reranker: Optional[BGEReranker] = None,
) -> str:
    """Execute dense search on ChromaDB followed by BGE Cross-Encoder reranking."""
    try:
        if not query or not query.strip():
            return "Error: Search query cannot be empty."

        store = chroma_store or ChromaStore()
        # Retrieve extra candidates from dense search to allow reranker to pick the best
        fetch_k = max(top_k * 3, 10)
        docs = store.query(project_id=project_id, query_text=query.strip(), top_k=fetch_k)

        if not docs:
            return f"No text chunks found for query '{query}' in project '{project_id}'."

        candidates: List[Dict[str, Any]] = []
        for d in docs:
            score = getattr(d, "similarity_score", d.metadata.get("score", 0.0))
            candidates.append({
                "content": d.content,
                "source": d.metadata.get("source", "unknown"),
                "page": d.metadata.get("page", 0),
                "score": score,
                "metadata": d.metadata,
            })

        # Apply BGE cross-encoder reranker
        engine = reranker or BGEReranker.get_instance()
        reranked = engine.rerank(query=query.strip(), candidates=candidates, top_k=top_k)

        formatted_chunks = []
        for i, item in enumerate(reranked, 1):
            source = item.get("source", "unknown")
            page = item.get("page", "?")
            score = item.get("rerank_score", item.get("reranker_score", item.get("score", 0.0)))
            content = item.get("content", "").strip()
            formatted_chunks.append(
                f"[Chunk {i} | Source: {source} (p. {page}) | Relevance: {score:.3f}]\n{content}"
            )

        return "\n\n".join(formatted_chunks)
    except Exception as e:
        logger.warning(f"search_text_chunks execution failed: {e}")
        return f"Error executing search_text_chunks: {str(e)}. Try refining your query."


# ============================================================================
# Tool 2: query_table_sql
# ============================================================================

class QueryTableSqlInput(BaseModel):
    sql_query: str = Field(
        description="A read-only SQL query (SELECT or WITH statement) to execute against tabular SQLite data."
    )
    project_id: str = Field(
        default="default",
        description="The project identifier whose table data is being queried."
    )


def execute_query_table_sql(
    sql_query: str,
    project_id: str = "default",
    table_store: Optional[TableStore] = None,
) -> str:
    """Execute a safe, read-only SQL query against the SQLite tabular store."""
    try:
        clean_query = (sql_query or "").strip()
        if not clean_query:
            store = table_store or TableStore()
            schema = store.get_schema_summary(project_id=project_id)
            return f"Error: sql_query cannot be empty. Available tables schema:\n{schema}"

        # Guardrails: Read-only verification
        normalized = clean_query.upper()
        if not (normalized.startswith("SELECT") or normalized.startswith("WITH")):
            return "Error: Security violation. Only read-only SELECT or WITH statements are allowed."

        forbidden_keywords = [
            "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
            "REPLACE", "TRUNCATE", "ATTACH", "DETACH", "PRAGMA", "VACUUM", "EXEC"
        ]
        tokens = [t.strip(";(), \t\n") for t in re.split(r"\s+", normalized)]
        for kw in forbidden_keywords:
            if kw in tokens:
                return f"Error: Security violation. The command '{kw}' is not allowed in read-only queries."

        # Execute query
        store = table_store or TableStore()
        rows = store.execute_sql(clean_query, max_rows=50)

        if not rows:
            return "Query executed successfully, but returned 0 rows."

        # Format rows into Markdown table
        headers = list(rows[0].keys())
        header_line = "| " + " | ".join(headers) + " |"
        sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        data_lines = []
        for r in rows:
            row_vals = [str(r.get(h, "")) if r.get(h) is not None else "NULL" for h in headers]
            data_lines.append("| " + " | ".join(row_vals) + " |")

        count_info = f"({len(rows)} rows returned)"
        return f"{header_line}\n{sep_line}\n" + "\n".join(data_lines) + f"\n\n{count_info}"
    except Exception as e:
        logger.warning(f"query_table_sql execution failed: {e}")
        store = table_store or TableStore()
        schema = ""
        try:
            schema = store.get_schema_summary(project_id=project_id)
        except Exception:
            pass
        hint = f"\nAvailable schema:\n{schema}" if schema else ""
        return f"SQL Error: {str(e)}.{hint}\nPlease check table and column names and adjust your SELECT query."


# ============================================================================
# Tool 3: search_figures
# ============================================================================

class SearchFiguresInput(BaseModel):
    query: str = Field(
        description="Text query describing the figure, diagram, image, chart, or caption to search for."
    )
    top_k: int = Field(
        default=3,
        description="The maximum number of figures to return."
    )
    project_id: str = Field(
        default="default",
        description="The project identifier for image retrieval."
    )


def execute_search_figures(
    query: str,
    top_k: int = 3,
    project_id: str = "default",
    image_store: Optional[ImageStore] = None,
) -> str:
    """Search for diagrams, figures, images, and captions using CLIP similarity and metadata search."""
    try:
        clean_query = (query or "").strip()
        if not clean_query:
            return "Error: Figure search query cannot be empty."

        store = image_store or ImageStore()

        # Step 1: Search metadata and captions
        metadata_results = []
        try:
            metadata_results = store.search_by_metadata_or_caption(
                project_id=project_id,
                query=clean_query,
                top_k=top_k * 2,
            )
        except Exception as e:
            logger.debug(f"ImageStore metadata search skipped or failed: {e}")

        # Step 2: Search via CLIP embeddings if available
        clip_results = []
        try:
            clip_results = store.search_by_text(
                project_id=project_id,
                query=clean_query,
                top_k=top_k,
            )
        except Exception as e:
            logger.debug(f"ImageStore CLIP search skipped or failed: {e}")

        # Deduplicate and combine results
        seen_ids = set()
        combined: List[Dict[str, Any]] = []

        for item in clip_results + metadata_results:
            item_id = item.get("id") or item.get("filename")
            if item_id and item_id not in seen_ids:
                seen_ids.add(item_id)
                combined.append(item)

        if not combined:
            return f"No figures or diagrams found matching '{clean_query}' in project '{project_id}'."

        formatted_figures = []
        for i, fig in enumerate(combined[:top_k], 1):
            meta = fig.get("metadata", {})
            filename = meta.get("filename") or fig.get("filename", "unknown_figure")
            page = meta.get("page", 1)
            desc = meta.get("description") or meta.get("caption") or fig.get("content", "No description provided.")
            score = fig.get("similarity_score")
            score_str = f" | Score: {score:.3f}" if score is not None else ""
            formatted_figures.append(
                f"[Figure {i}: {filename} (p. {page}){score_str}]\nDescription: {desc}"
            )

        return "\n\n".join(formatted_figures)
    except Exception as e:
        logger.warning(f"search_figures execution failed: {e}")
        return f"Error executing search_figures: {str(e)}. Try a different visual description."


# ============================================================================
# Factory and Default Tool Exports
# ============================================================================

def create_react_tools(
    project_id: str = "default",
    chroma_store: Optional[ChromaStore] = None,
    table_store: Optional[TableStore] = None,
    image_store: Optional[ImageStore] = None,
    reranker: Optional[BGEReranker] = None,
) -> List[CallableStructuredTool]:
    """
    Factory function returning the 3 typed ReAct tools configured with specific store instances.
    """
    default_pid = project_id

    def _search_text_chunks(query: str, top_k: int = 4, project_id: Optional[str] = None) -> str:
        """Search for relevant document text chunks in the knowledge base using dense vector search and cross-encoder reranking."""
        actual_pid = project_id if (project_id and project_id != "default") else default_pid
        return execute_search_text_chunks(
            query=query,
            top_k=top_k,
            project_id=actual_pid,
            chroma_store=chroma_store,
            reranker=reranker,
        )

    def _query_table_sql(sql_query: str, project_id: Optional[str] = None) -> str:
        """Execute a read-only SQL query against structured tabular data stored in the project SQLite database."""
        actual_pid = project_id if (project_id and project_id != "default") else default_pid
        return execute_query_table_sql(
            sql_query=sql_query,
            project_id=actual_pid,
            table_store=table_store,
        )

    def _search_figures(query: str, top_k: int = 3, project_id: Optional[str] = None) -> str:
        """Search for diagrams, figures, images, and chart captions in the project."""
        actual_pid = project_id if (project_id and project_id != "default") else default_pid
        return execute_search_figures(
            query=query,
            top_k=top_k,
            project_id=actual_pid,
            image_store=image_store,
        )

    tool_text = CallableStructuredTool.from_function(
        func=_search_text_chunks,
        name="search_text_chunks",
        description="Search for relevant document text chunks in the knowledge base using dense vector search and cross-encoder reranking.",
        args_schema=SearchTextChunksInput,
    )

    tool_sql = CallableStructuredTool.from_function(
        func=_query_table_sql,
        name="query_table_sql",
        description="Execute a read-only SQL query (SELECT/WITH) against structured tabular data in SQLite.",
        args_schema=QueryTableSqlInput,
    )

    tool_figures = CallableStructuredTool.from_function(
        func=_search_figures,
        name="search_figures",
        description="Search for diagrams, figures, charts, and image captions in the project knowledge base.",
        args_schema=SearchFiguresInput,
    )

    return [tool_text, tool_sql, tool_figures]


# Default tool instances using default storage backends
search_text_chunks: CallableStructuredTool = CallableStructuredTool.from_function(
    func=execute_search_text_chunks,
    name="search_text_chunks",
    description="Search for relevant document text chunks in the knowledge base using dense vector search and cross-encoder reranking.",
    args_schema=SearchTextChunksInput,
)

query_table_sql: CallableStructuredTool = CallableStructuredTool.from_function(
    func=execute_query_table_sql,
    name="query_table_sql",
    description="Execute a read-only SQL query (SELECT/WITH) against structured tabular data in SQLite.",
    args_schema=QueryTableSqlInput,
)

search_figures: CallableStructuredTool = CallableStructuredTool.from_function(
    func=execute_search_figures,
    name="search_figures",
    description="Search for diagrams, figures, charts, and image captions in the project knowledge base.",
    args_schema=SearchFiguresInput,
)

__all__ = [
    "CallableStructuredTool",
    "SearchTextChunksInput",
    "QueryTableSqlInput",
    "SearchFiguresInput",
    "execute_search_text_chunks",
    "execute_query_table_sql",
    "execute_search_figures",
    "create_react_tools",
    "search_text_chunks",
    "query_table_sql",
    "search_figures",
]
