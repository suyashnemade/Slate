import json
import sqlite3
import uuid
import shutil
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import numpy as np

from ..errors import IngestionError, RetrievalError, ConfigurationError
from .embeddings import CLIPEmbeddingService


class ImageStore:
    """
    ImageStore for storing and retrieving image data as part of a hybrid storage approach.
    
    Stores image files in the filesystem and metadata + CLIP vectors in a SQLite database per project.
    Works alongside ChromaDB (for text vectors) and TableStore (for tabular data).
    """

    def __init__(self, base_path: str = "storage"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.projects_dir = self.base_path / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def _get_project_dir(self, project_id: str) -> Path:
        project_dir = self.projects_dir / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / "images").mkdir(parents=True, exist_ok=True)
        return project_dir

    def _get_metadata_db_path(self, project_id: str) -> Path:
        return self._get_project_dir(project_id) / "metadata.db"

    def _init_db(self, project_id: str) -> None:
        try:
            db_path = self._get_metadata_db_path(project_id)
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS images (
                        id TEXT PRIMARY KEY,
                        stored_filename TEXT,
                        metadata TEXT,
                        embedding TEXT
                    )
                """)
                conn.commit()
            finally:
                conn.close()
        except Exception as e:
            raise ConfigurationError(
                message="Failed to initialize database",
                details={"original_exception": f"{type(e).__name__}: {str(e)}"},
            ) from e

    def add_image(
        self,
        project_id: str,
        image_data: bytes,
        metadata: Dict[str, Any],
        image_id: Optional[str] = None,
    ) -> str:
        try:
            if image_id is None:
                image_id = str(uuid.uuid4())

            original_filename = metadata.get("filename")
            if original_filename is None:
                raise ValueError("Metadata must contain 'filename' for the image")

            ext = Path(original_filename).suffix or ".bin"
            stored_filename = f"{image_id}{ext}"
            project_dir = self._get_project_dir(project_id)
            filepath = project_dir / "images" / stored_filename

            with open(filepath, "wb") as f:
                f.write(image_data)

            # Compute CLIP vector
            embedding_json = None
            try:
                clip_service = CLIPEmbeddingService.get_instance()
                vector = clip_service.embed_image(filepath)
                embedding_json = json.dumps(vector)
            except Exception:
                embedding_json = None

            self._init_db(project_id)
            db_path = self._get_metadata_db_path(project_id)
            metadata_json = json.dumps(metadata)

            conn = sqlite3.connect(db_path)
            try:
                conn.execute(
                    "INSERT INTO images (id, stored_filename, metadata, embedding) VALUES (?, ?, ?, ?)",
                    (image_id, stored_filename, metadata_json, embedding_json),
                )
                conn.commit()
            finally:
                conn.close()

            return image_id
        except Exception as e:
            raise IngestionError(
                message="Failed to add image",
                details={"original_exception": f"{type(e).__name__}: {str(e)}"},
            ) from e

    def get_image(self, project_id: str, image_id: str) -> Tuple[bytes, Dict[str, Any]]:
        try:
            self._init_db(project_id)
            db_path = self._get_metadata_db_path(project_id)
            conn = sqlite3.connect(db_path)
            try:
                cursor = conn.execute(
                    "SELECT stored_filename, metadata FROM images WHERE id = ?",
                    (image_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise FileNotFoundError(f"Image with id {image_id} not found in project {project_id}")
                stored_filename, metadata_json = row
                metadata = json.loads(metadata_json)

                project_dir = self._get_project_dir(project_id)
                filepath = project_dir / "images" / stored_filename
                with open(filepath, "rb") as f:
                    image_data = f.read()

                return image_data, metadata
            finally:
                conn.close()
        except Exception as e:
            raise RetrievalError(
                message="Failed to retrieve image",
                details={"original_exception": f"{type(e).__name__}: {str(e)}"},
            ) from e

    def search_by_text(
        self,
        project_id: str,
        query: str,
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """Search images using CLIP text-to-image cosine similarity."""
        try:
            self._init_db(project_id)
            db_path = self._get_metadata_db_path(project_id)

            clip_service = CLIPEmbeddingService.get_instance()
            query_vec = np.array(clip_service.embed_text(query), dtype=np.float32)
            query_norm = np.linalg.norm(query_vec)
            if query_norm > 0:
                query_vec /= query_norm

            conn = sqlite3.connect(db_path)
            try:
                rows = conn.execute(
                    "SELECT id, stored_filename, metadata, embedding FROM images WHERE embedding IS NOT NULL"
                ).fetchall()
            finally:
                conn.close()

            scored = []
            for img_id, fname, meta_str, emb_str in rows:
                if not emb_str:
                    continue
                emb = np.array(json.loads(emb_str), dtype=np.float32)
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb /= norm
                score = float(np.dot(query_vec, emb))
                meta = json.loads(meta_str)
                scored.append({
                    "id": img_id,
                    "filename": fname,
                    "metadata": meta,
                    "similarity_score": score,
                    "content": f"[Image: {meta.get('filename', fname)} - Page {meta.get('page', 1)}]"
                })

            scored.sort(key=lambda x: x["similarity_score"], reverse=True)
            return scored[:top_k]
        except Exception as e:
            raise RetrievalError(
                message="Failed to search images by text",
                details={"original_exception": f"{type(e).__name__}: {str(e)}"},
            ) from e

    def search_by_metadata_or_caption(
        self,
        project_id: str,
        query: str,
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """Search images by text match in metadata (description, caption, filename)."""
        try:
            self._init_db(project_id)
            db_path = self._get_metadata_db_path(project_id)
            conn = sqlite3.connect(db_path)
            try:
                pattern = f"%{query}%"
                rows = conn.execute(
                    "SELECT id, stored_filename, metadata FROM images WHERE metadata LIKE ? OR stored_filename LIKE ?",
                    (pattern, pattern),
                ).fetchall()
            finally:
                conn.close()

            results = []
            for img_id, fname, meta_str in rows[:top_k]:
                meta = json.loads(meta_str) if meta_str else {}
                desc = meta.get("description") or meta.get("caption") or fname
                results.append({
                    "id": img_id,
                    "filename": fname,
                    "metadata": meta,
                    "similarity_score": 1.0,
                    "content": f"[Image: {meta.get('filename', fname)} - Page {meta.get('page', 1)} | Description: {desc}]"
                })
            return results
        except Exception as e:
            raise RetrievalError(
                message="Failed to search images by metadata/caption",
                details={"original_exception": f"{type(e).__name__}: {str(e)}"},
            ) from e

    def query_images(self, project_id: str, criteria: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        try:
            self._init_db(project_id)
            db_path = self._get_metadata_db_path(project_id)
            conn = sqlite3.connect(db_path)
            try:
                conditions = []
                params = []
                for key, value in criteria.items():
                    conditions.append(f"json_extract(metadata, ?) = ?")
                    params.append(f"$.{key}")
                    params.append(value if not isinstance(value, (dict, list)) else json.dumps(value))

                where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
                sql = f"SELECT id, metadata FROM images {where_clause}"
                cursor = conn.execute(sql, params)
                rows = cursor.fetchall()

                return [(row[0], json.loads(row[1])) for row in rows]
            finally:
                conn.close()
        except Exception as e:
            raise RetrievalError(
                message="Failed to query images",
                details={"original_exception": f"{type(e).__name__}: {str(e)}"},
            ) from e

    def delete_project_data(self, project_id: str) -> bool:
        import gc
        gc.collect()
        project_dir = self.projects_dir / project_id
        if project_dir.exists():
            try:
                shutil.rmtree(project_dir)
                return True
            except Exception as e:
                raise IngestionError(
                    message="Failed to delete project data",
                    details={"original_exception": f"{type(e).__name__}: {str(e)}"},
                ) from e
        return True
