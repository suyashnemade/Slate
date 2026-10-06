import sqlite3
import json
import os
from typing import List, Dict, Any, Optional
from src.errors import IngestionError, RetrievalError, ConfigurationError


class TableStore:
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize the TableStore with a SQLite database.

        Args:
            db_path: Path to the SQLite database file. Defaults to settings.SQLITE_DB_PATH.
        """
        if db_path is None:
            from ..config import settings
            db_path = settings.SQLITE_DB_PATH
        self.db_path = db_path
        # Ensure the directory exists
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.create_tables()

    def get_connection(self):
        """
        Create a connection to the SQLite database.
        """
        conn = sqlite3.connect(self.db_path)
        # Enable foreign key support
        conn.execute("PRAGMA foreign_keys = ON")
        # Enable JSON1 extension (it's built-in, but we can use json functions)
        return conn

    def create_tables(self):
        """
        Create the necessary tables if they don't exist.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Tables table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tables (
                    table_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    table_name TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    extra_metadata JSON
                )
            """)
            # Table cells table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS table_cells (
                    cell_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    table_id INTEGER NOT NULL,
                    row_index INTEGER NOT NULL,
                    column_name TEXT NOT NULL,
                    cell_value TEXT,
                    FOREIGN KEY (table_id) REFERENCES tables(table_id),
                    UNIQUE(table_id, row_index, column_name)
                )
            """)
            # Index on cell_value for faster content search
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_table_cells_cell_value 
                ON table_cells(cell_value)
            """)
            # Index on project_id and table_name for metadata queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_tables_project_id 
                ON tables(project_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_tables_table_name 
                ON tables(table_name)
            """)
            conn.commit()

    def add_table(self, project_id: str, table_name: str, rows: List[Dict[str, Any]], 
                   extra_metadata: Optional[Dict] = None) -> int:
        """
        Add a table to the store.

        Args:
            project_id: ID of the project this table belongs to.
            table_name: Name of the table.
            rows: List of dictionaries representing the rows (each dict is a row).
            extra_metadata: Optional dictionary for additional table-level metadata.

        Returns:
            The table_id of the newly added table.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Insert into tables table
            cursor.execute(
                """
                INSERT INTO tables (project_id, table_name, extra_metadata)
                VALUES (?, ?, ?)
                """,
                (project_id, table_name, json.dumps(extra_metadata) if extra_metadata else None)
            )
            table_id = cursor.lastrowid

            # Insert each row and its cells
            for row_idx, row in enumerate(rows):
                for column_name, cell_value in row.items():
                    # Convert cell value to string for storage (we store everything as TEXT)
                    # But we keep the original type in the JSON? We are storing as TEXT.
                    # For simplicity, we convert to string. If we need to preserve type, we might store as JSON.
                    # However, for querying by content, we want to be able to search strings.
                    # We'll store the string representation, but note: numbers and booleans will be converted.
                    # Alternatively, we can store the value as JSON to preserve type, but then querying by content
                    # would require json_extract and we would have to search for stringified values.
                    # Let's store as TEXT and convert to string. We'll store the string representation.
                    # For None, we store an empty string or NULL? We'll store NULL for None.
                    if cell_value is None:
                        cell_value_to_store = None
                    else:
                        cell_value_to_store = str(cell_value)

                    cursor.execute(
                        """
                        INSERT INTO table_cells (table_id, row_index, column_name, cell_value)
                        VALUES (?, ?, ?, ?)
                        """,
                        (table_id, row_idx, column_name, cell_value_to_store)
                    )

            # Also create/populate dedicated relational table for direct Text-to-SQL queries
            sanitized_name = "".join(c if c.isalnum() or c == "_" else "_" for c in (table_name or "table")).strip("_")
            if sanitized_name and rows:
                col_names = list(rows[0].keys())
                col_defs = ", ".join([f'"{col}" TEXT' for col in col_names])
                cursor.execute(f'CREATE TABLE IF NOT EXISTS "{sanitized_name}" ({col_defs})')
                placeholders = ", ".join(["?"] * len(col_names))
                cols_str = ", ".join([f'"{col}"' for col in col_names])
                for row in rows:
                    row_vals = [str(row.get(c, "")) if row.get(c) is not None else None for c in col_names]
                    cursor.execute(f'INSERT INTO "{sanitized_name}" ({cols_str}) VALUES ({placeholders})', row_vals)

            conn.commit()
            return table_id

    def get_table(self, table_id: int) -> Optional[Dict]:
        """
        Retrieve a table by its ID, including its rows and metadata.

        Args:
            table_id: The ID of the table to retrieve.

        Returns:
            A dictionary representing the table with keys:
                - table_id
                - project_id
                - table_name
                - created_at
                - extra_metadata (as a dict)
                - rows (list of dicts, each dict is a row)
            Returns None if the table does not exist.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Get table metadata
            cursor.execute(
                """
                SELECT table_id, project_id, table_name, created_at, extra_metadata
                FROM tables
                WHERE table_id = ?
                """,
                (table_id,)
            )
            table_row = cursor.fetchone()
            if not table_row:
                return None

            table_id, project_id, table_name, created_at, extra_metadata_json = table_row
            extra_metadata = json.loads(extra_metadata_json) if extra_metadata_json else {}

            # Get cells for this table
            cursor.execute(
                """
                SELECT row_index, column_name, cell_value
                FROM table_cells
                WHERE table_id = ?
                ORDER BY row_index, column_name
                """,
                (table_id,)
            )
            cells = cursor.fetchall()

            # Reconstruct rows
            rows_dict = {}
            for row_idx, column_name, cell_value in cells:
                if row_idx not in rows_dict:
                    rows_dict[row_idx] = {}
                # We stored cell_value as string, but we might want to convert back to original type?
                # Since we don't have the original type, we leave it as string.
                # If the cell_value is None (we stored as NULL), we set to None.
                rows_dict[row_idx][column_name] = cell_value

            # Convert to list of rows sorted by row_index
            rows = [rows_dict[idx] for idx in sorted(rows_dict.keys())]

            return {
                "table_id": table_id,
                "project_id": project_id,
                "table_name": table_name,
                "created_at": created_at,
                "extra_metadata": extra_metadata,
                "rows": rows
            }

    def query_tables_by_content(self, project_id: str, search_term: str) -> List[Dict]:
        """
        Query tables that contain a cell with the given search term (as a string) in the given project.

        Args:
            project_id: The project ID to search within.
            search_term: The term to search for in cell values (string match).

        Returns:
            A list of table dictionaries (without the rows to avoid large data) that match.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # We'll get distinct table_ids that have a cell matching the search_term in the project.
            cursor.execute(
                """
                SELECT DISTINCT t.table_id, t.project_id, t.table_name, t.created_at, t.extra_metadata
                FROM tables t
                JOIN table_cells tc ON t.table_id = tc.table_id
                WHERE t.project_id = ? AND tc.cell_value LIKE ?
                """,
                (project_id, f'%{search_term}%')
            )
            tables = []
            for row in cursor.fetchall():
                table_id, project_id, table_name, created_at, extra_metadata_json = row
                extra_metadata = json.loads(extra_metadata_json) if extra_metadata_json else {}
                tables.append({
                    "table_id": table_id,
                    "project_id": project_id,
                    "table_name": table_name,
                    "created_at": created_at,
                    "extra_metadata": extra_metadata
                })
            return tables

    def query_tables_by_metadata(self, project_id: str, metadata_filters: Dict[str, Any]) -> List[Dict]:
        """
        Query tables by metadata filters in the given project.

        Args:
            project_id: The project ID to search within.
            metadata_filters: A dictionary of metadata filters. 
                Keys can be: 'table_name' or keys in the extra_metadata JSON.
                For extra_metadata, we use JSON extraction.

        Returns:
            A list of table dictionaries (without the rows) that match.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # We'll build the query dynamically.
            base_query = """
                SELECT table_id, project_id, table_name, created_at, extra_metadata
                FROM tables
                WHERE project_id = ?
            """
            params = [project_id]

            # Add filters for table_name and extra_metadata keys
            conditions = []
            for key, value in metadata_filters.items():
                if key == "table_name":
                    conditions.append("table_name = ?")
                    params.append(value)
                else:
                    # Assume it's a key in the extra_metadata JSON
                    conditions.append(f"json_extract(extra_metadata, '$.{key}') = ?")
                    params.append(value)

            if conditions:
                base_query += " AND " + " AND ".join(conditions)

            cursor.execute(base_query, params)
            tables = []
            for row in cursor.fetchall():
                table_id, project_id, table_name, created_at, extra_metadata_json = row
                extra_metadata = json.loads(extra_metadata_json) if extra_metadata_json else {}
                tables.append({
                    "table_id": table_id,
                    "project_id": project_id,
                    "table_name": table_name,
                    "created_at": created_at,
                    "extra_metadata": extra_metadata
                })
            return tables

    def list_tables(self, project_id: str) -> List[Dict]:
        """List all tables for a given project_id."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT table_id, project_id, table_name, created_at, extra_metadata FROM tables WHERE project_id = ?",
                (project_id,),
            )
            tables = []
            for row in cursor.fetchall():
                t_id, p_id, t_name, c_at, meta_json = row
                tables.append({
                    "table_id": t_id,
                    "project_id": p_id,
                    "table_name": t_name,
                    "created_at": c_at,
                    "extra_metadata": json.loads(meta_json) if meta_json else {},
                })
            return tables

    def delete_table(self, table_id: int) -> bool:
        """Delete a single table and its cells."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM table_cells WHERE table_id = ?", (table_id,))
            cursor.execute("DELETE FROM tables WHERE table_id = ?", (table_id,))
            conn.commit()
            return cursor.rowcount > 0
    def delete_project_data(self, project_id: str) -> bool:
        """
        Delete all table and cell data for a given project_id.

        Args:
            project_id: The ID of the project whose data should be deleted.

        Returns:
            True if successful, False otherwise.
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                # First, delete from table_cells for tables in the project
                cursor.execute("""
                    DELETE FROM table_cells
                    WHERE table_id IN (
                        SELECT table_id FROM tables WHERE project_id = ?
                    )
                """, (project_id,))
                # Then, delete from tables for the project
                cursor.execute("""
                    DELETE FROM tables
                    WHERE project_id = ?
                """, (project_id,))
                conn.commit()
                return True
        except Exception as e:
            # Optionally, log the error
            print(f"Error deleting project data for project_id {project_id}: {e}")
            return False

    def execute_sql(self, query: str, params: Optional[Any] = None, max_rows: int = 50) -> List[Dict[str, Any]]:
        """
        Execute a read-only SQL query against the SQLite database.
        Returns a list of dicts where each dict maps column_name -> value.
        """
        stripped = query.strip()
        upper = stripped.upper()
        if not (upper.startswith("SELECT") or upper.startswith("WITH")):
            raise ValueError("Only read-only SELECT or WITH statements are allowed.")

        # Check for forbidden mutation keywords
        forbidden = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "TRUNCATE", "ATTACH", "DETACH", "PRAGMA"]
        tokens = [t.strip(";() \t\n") for t in upper.split()]
        for kw in forbidden:
            if kw in tokens:
                raise ValueError(f"Dangerous or non-read-only SQL keyword '{kw}' is forbidden.")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params or ())
            col_names = [d[0] for d in cursor.description] if cursor.description else []
            rows = cursor.fetchmany(max_rows)
            return [dict(zip(col_names, row)) for row in rows]

    def get_schema_summary(self, project_id: Optional[str] = None) -> str:
        """Return a human-readable schema summary of available tables in SQLite."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            table_names = [r[0] for r in cursor.fetchall()]

            summaries = []
            for t_name in table_names:
                cursor.execute(f'PRAGMA table_info("{t_name}")')
                cols = [f"{col[1]} ({col[2]})" for col in cursor.fetchall()]
                summaries.append(f"Table '{t_name}': columns: [{', '.join(cols)}]")

            if not summaries:
                return "No tables currently registered in SQLite database."
            return "\n".join(summaries)
