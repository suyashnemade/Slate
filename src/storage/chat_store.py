import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from ..config import settings


class ChatStore:
    """Persistent SQLite store for multi-turn conversations and message history."""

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
                CREATE TABLE IF NOT EXISTS conversations (
                    chat_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    project_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations JSON,
                    grade JSON,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (chat_id) REFERENCES conversations(chat_id) ON DELETE CASCADE
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_conv_project ON conversations(project_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_msg_chat ON messages(chat_id)")
            conn.commit()

    def create_conversation(self, project_id: str, title: Optional[str] = None, chat_id: Optional[str] = None) -> str:
        cid = chat_id or f"chat_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()
        t = title or "New Conversation"
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO conversations (chat_id, project_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cid, project_id, t, now, now),
            )
            conn.commit()
        return cid

    def add_message(
        self,
        chat_id: str,
        project_id: str,
        role: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        grade: Optional[Dict[str, Any]] = None,
    ) -> int:
        self.create_conversation(project_id=project_id, chat_id=chat_id)
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (chat_id, project_id, role, content, citations, grade, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    project_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    json.dumps(grade) if grade else None,
                    now,
                ),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE chat_id = ?", (now, chat_id))
            conn.commit()
            return cur.lastrowid

    def get_messages(self, chat_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, chat_id, project_id, role, content, citations, grade, created_at
                FROM messages WHERE chat_id = ? ORDER BY id ASC LIMIT ?
                """,
                (chat_id, limit),
            ).fetchall()
            results = []
            for r in rows:
                m = dict(r)
                if m.get("citations"):
                    try:
                        m["citations"] = json.loads(m["citations"])
                    except Exception:
                        pass
                if m.get("grade"):
                    try:
                        m["grade"] = json.loads(m["grade"])
                    except Exception:
                        pass
                results.append(m)
            return results

    def get_langchain_messages(self, chat_id: str, limit: int = 20) -> List[BaseMessage]:
        """Converts stored conversation history to a list of LangChain BaseMessage objects."""
        raw_msgs = self.get_messages(chat_id=chat_id, limit=limit)
        lc_msgs: List[BaseMessage] = []
        for m in raw_msgs:
            role = m["role"].lower()
            if role in ("user", "human"):
                lc_msgs.append(HumanMessage(content=m["content"]))
            elif role in ("assistant", "ai"):
                lc_msgs.append(AIMessage(content=m["content"]))
            elif role in ("system",):
                lc_msgs.append(SystemMessage(content=m["content"]))
        return lc_msgs

    def list_conversations(self, project_id: str) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT chat_id, project_id, title, created_at, updated_at
                FROM conversations WHERE project_id = ? ORDER BY updated_at DESC
                """,
                (project_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_conversation(self, chat_id: str) -> bool:
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE chat_id = ?", (chat_id,))
            conn.commit()
            return cur.rowcount > 0
