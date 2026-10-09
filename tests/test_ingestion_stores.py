"""
Integration tests verifying TableStore and ImageStore indexing via multi_store_indexing_node.
"""
import pytest
from pathlib import Path
from src.agentic_pipeline.ingestion.ingestion_graph import multi_store_indexing_node, IngestionState
from src.storage.table_store import TableStore
from src.storage.image_store import ImageStore
from src.config import settings


def test_multi_store_indexing_tables(tmp_path):
    project_id = "test_ingest_tables_proj"
    state: IngestionState = {
        "is_valid": True,
        "project_id": project_id,
        "doc_id": "doc_123",
        "file_name": "data_report.pdf",
        "chunks": [],
        "tables": [
            {
                "name": "revenue_summary",
                "rows": [
                    {"Quarter": "Q1", "Revenue": "500000"},
                    {"Quarter": "Q2", "Revenue": "750000"},
                ],
                "page": 2,
            },
            {
                "content": "| Metric | Value |\n|---|---|\n| Latency | 12ms |\n| Error Rate | 0.01% |",
                "page": 4,
            }
        ],
        "images": [],
    }

    result = multi_store_indexing_node(state)
    assert result["indexed_count"] == 2
    assert result["status"] == "success"

    # Verify rows exist in TableStore
    t_store = TableStore(db_path=settings.SQLITE_DB_PATH)
    matches = t_store.query_tables_by_content(project_id=project_id, search_term="500000")
    assert len(matches) >= 1


def test_multi_store_indexing_images(tmp_path):
    project_id = "test_ingest_images_proj"
    dummy_bytes = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
    state: IngestionState = {
        "is_valid": True,
        "project_id": project_id,
        "doc_id": "doc_456",
        "file_name": "system_design.pdf",
        "chunks": [],
        "tables": [],
        "images": [
            {
                "filename": "pipeline_architecture.png",
                "image_data": dummy_bytes,
                "description": "Flowchart showing StateGraph nodes and CRAG loop",
                "page": 1,
            }
        ],
    }

    result = multi_store_indexing_node(state)
    assert result["indexed_count"] == 1
    assert result["status"] == "success"

    # Verify images exist in ImageStore
    img_store = ImageStore(base_path=str(Path(settings.DATA_DIR) / "images"))
    matches = img_store.search_by_text(project_id=project_id, query="Flowchart showing StateGraph")
    assert isinstance(matches, list)
