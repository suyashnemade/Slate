"""
Unit test suite for ReAct tools in Slate.
Covers search_text_chunks, query_table_sql, search_figures, and create_react_tools.
"""

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from src.agentic_pipeline.tools import (
    search_text_chunks,
    query_table_sql,
    search_figures,
    create_react_tools,
    execute_search_text_chunks,
    execute_query_table_sql,
    execute_search_figures,
)
from src.storage.chroma_store import ChromaStore
from src.storage.table_store import TableStore
from src.storage.image_store import ImageStore
from src.ingestion.chunker import DocumentChunker
from src.ingestion.loader import DocumentLoader


# ============================================================================
# Tool 1: search_text_chunks Tests
# ============================================================================

def test_search_text_chunks_valid(tmp_path: Path):
    chroma = ChromaStore(persist_dir=str(tmp_path / "chroma"))
    project_id = "p_test"

    doc = DocumentLoader.load_text(
        "The Attention mechanism enables Transformer models to process all tokens in parallel.",
        source_name="transformer.txt",
    )
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
    chunks = chunker.split_documents(doc, project_id=project_id)
    chroma.add_chunks(project_id, chunks)

    # Test via create_react_tools
    tools = create_react_tools(project_id=project_id, chroma_store=chroma)
    text_tool = next(t for t in tools if t.name == "search_text_chunks")

    # Direct function invocation
    result = text_tool(query="Attention mechanism")
    assert "transformer.txt" in result
    assert "Attention mechanism" in result
    assert "Relevance:" in result

    # LangChain .invoke invocation
    invoke_result = text_tool.invoke({"query": "Attention mechanism"})
    assert "transformer.txt" in invoke_result


def test_search_text_chunks_no_results(tmp_path: Path):
    chroma = ChromaStore(persist_dir=str(tmp_path / "chroma_empty"))
    result = execute_search_text_chunks(
        query="nonexistent term",
        project_id="empty_proj",
        chroma_store=chroma,
    )
    assert "No text chunks found" in result


def test_search_text_chunks_empty_query():
    result = execute_search_text_chunks(query="")
    assert "Error: Search query cannot be empty." in result


def test_search_text_chunks_error_handling():
    mock_store = MagicMock()
    mock_store.query.side_effect = RuntimeError("Chroma connection error")

    result = execute_search_text_chunks(
        query="test query",
        chroma_store=mock_store,
    )
    assert "Error executing search_text_chunks: Chroma connection error" in result


# ============================================================================
# Tool 2: query_table_sql Tests
# ============================================================================

def test_query_table_sql_valid(tmp_path: Path):
    db_file = str(tmp_path / "test_tables.db")
    store = TableStore(db_path=db_file)
    project_id = "fin_proj"

    rows = [
        {"Year": "2023", "Revenue": "500", "Profit": "50"},
        {"Year": "2024", "Revenue": "800", "Profit": "90"},
        {"Year": "2025", "Revenue": "1200", "Profit": "150"},
    ]
    store.add_table(
        project_id=project_id,
        table_name="financials",
        rows=rows,
        extra_metadata={"source": "report.pdf", "page": 4},
    )

    tools = create_react_tools(project_id=project_id, table_store=store)
    sql_tool = next(t for t in tools if t.name == "query_table_sql")

    # Query dedicated table
    res = sql_tool(sql_query='SELECT Year, Revenue FROM financials WHERE Year = "2024"')
    assert "2024" in res
    assert "800" in res
    assert "|" in res  # Markdown table format

    # Query via .invoke
    invoke_res = sql_tool.invoke({"sql_query": "SELECT * FROM financials ORDER BY Year DESC"})
    assert "2025" in invoke_res
    assert "3 rows returned" in invoke_res


def test_query_table_sql_blocks_mutations(tmp_path: Path):
    db_file = str(tmp_path / "safe_tables.db")
    store = TableStore(db_path=db_file)

    # Test DROP
    res_drop = execute_query_table_sql(
        sql_query="DROP TABLE tables",
        table_store=store,
    )
    assert "Security violation" in res_drop

    # Test DELETE
    res_del = execute_query_table_sql(
        sql_query="DELETE FROM table_cells",
        table_store=store,
    )
    assert "Security violation" in res_del

    # Test UPDATE
    res_up = execute_query_table_sql(
        sql_query="UPDATE tables SET table_name = 'hacked'",
        table_store=store,
    )
    assert "Security violation" in res_up

    # Test INSERT
    res_ins = execute_query_table_sql(
        sql_query="INSERT INTO tables (project_id) VALUES ('evil')",
        table_store=store,
    )
    assert "Security violation" in res_ins


def test_query_table_sql_empty_and_syntax_error(tmp_path: Path):
    db_file = str(tmp_path / "syntax_tables.db")
    store = TableStore(db_path=db_file)

    # Empty query provides schema hint
    res_empty = execute_query_table_sql(sql_query="", table_store=store)
    assert "Error: sql_query cannot be empty" in res_empty

    # Invalid syntax returns informative SQL error
    res_syntax = execute_query_table_sql(sql_query="SELECT FROM invalid syntax", table_store=store)
    assert "SQL Error" in res_syntax


# ============================================================================
# Tool 3: search_figures Tests
# ============================================================================

def test_search_figures_valid(tmp_path: Path):
    img_dir = str(tmp_path / "images")
    store = ImageStore(base_path=img_dir)
    project_id = "img_proj"

    dummy_bytes = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
    store.add_image(
        project_id=project_id,
        image_data=dummy_bytes,
        metadata={
            "filename": "pipeline_diagram.png",
            "source": "paper.pdf",
            "page": 2,
            "description": "System architecture diagram illustrating the LangGraph query router.",
        },
    )

    tools = create_react_tools(project_id=project_id, image_store=store)
    fig_tool = next(t for t in tools if t.name == "search_figures")

    # Call directly
    res = fig_tool(query="LangGraph router architecture")
    assert "pipeline_diagram.png" in res
    assert "p. 2" in res

    # Call via .invoke
    invoke_res = fig_tool.invoke({"query": "architecture"})
    assert "pipeline_diagram.png" in invoke_res


def test_search_figures_empty_query():
    res = execute_search_figures(query="")
    assert "Error: Figure search query cannot be empty." in res


def test_search_figures_no_results(tmp_path: Path):
    img_dir = str(tmp_path / "empty_images")
    store = ImageStore(base_path=img_dir)
    res = execute_search_figures(
        query="spaceship blueprint",
        project_id="test_proj",
        image_store=store,
    )
    assert "No figures or diagrams found" in res


# ============================================================================
# Tool Metadata and Schema Verification Tests
# ============================================================================

def test_react_tool_specifications():
    tools = create_react_tools()
    assert len(tools) == 3

    tool_names = [t.name for t in tools]
    assert "search_text_chunks" in tool_names
    assert "query_table_sql" in tool_names
    assert "search_figures" in tool_names

    for t in tools:
        assert t.description is not None and len(t.description) > 10
        assert t.args_schema is not None
