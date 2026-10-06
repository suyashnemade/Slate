import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import settings
from ..errors import IngestionError


class DocumentRegistry:
    """Persistent SQLite registry tracking documents across project workspaces."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or settings.SQLITE_DB_PATH
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size INTEGER DEFAULT 0,
                    page_count INTEGER DEFAULT 0,
                    chunk_count INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'registered',
                    error TEXT,
                    metadata JSON,
                    registered_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_project ON documents(project_id)")
            conn.commit()

    def register_document(
        self,
        project_id: str,
        filename: str,
        file_path: str,
        file_type: str,
        file_size: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        document_id = f"doc_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, project_id, filename, file_path,
                    file_type, file_size, status, metadata, registered_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'registered', ?, ?, ?)
                """,
                (
                    document_id,
                    project_id,
                    filename,
                    file_path,
                    file_type,
                    file_size,
                    json.dumps(metadata or {}),
                    now,
                    now,
                ),
            )
            conn.commit()
        return document_id

    def update_status(
        self,
        document_id: str,
        status: str,
        chunk_count: Optional[int] = None,
        page_count: Optional[int] = None,
        error: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        updates = ["status = ?", "updated_at = ?"]
        params: List[Any] = [status, now]

        if chunk_count is not None:
            updates.append("chunk_count = ?")
            params.append(chunk_count)
        if page_count is not None:
            updates.append("page_count = ?")
            params.append(page_count)
        if error is not None:
            updates.append("error = ?")
            params.append(error)

        params.append(document_id)
        sql = f"UPDATE documents SET {', '.join(updates)} WHERE document_id = ?"

        with self._get_connection() as conn:
            conn.execute(sql, params)
            conn.commit()

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            if not row:
                return None
            doc = dict(row)
            if doc.get("metadata"):
                doc["metadata"] = json.loads(doc["metadata"])
            return doc

    def list_documents(self, project_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE project_id = ? ORDER BY registered_at DESC",
                (project_id,),
            ).fetchall()
            results = []
            for r in rows:
                doc = dict(r)
                if doc.get("metadata"):
                    try:
                        doc["metadata"] = json.loads(doc["metadata"])
                    except Exception:
                        pass
                results.append(doc)
            return results

    def delete_document(self, document_id: str) -> bool:
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            conn.commit()
            return cur.rowcount > 0

    def delete_project_documents(self, project_id: str) -> int:
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM documents WHERE project_id = ?", (project_id,))
            conn.commit()
            return cur.rowcount
