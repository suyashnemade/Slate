"""
Hybrid Store coordinating ChromaStore (text/vectors), TableStore (tabular data), and ImageStore (image data).
"""

from typing import Any, Dict, List, Optional
import os

from ..config import settings
from ..errors import ConfigurationError, IngestionError, RetrievalError
from .chroma_store import ChromaStore, SearchResult
from .table_store import TableStore
from .image_store import ImageStore


class HybridStore:
    """Manages persistent storage with separate stores for different modalities."""

    def __init__(
        self,
        chroma_persist_dir: Optional[str] = None,
        table_db_path: Optional[str] = None,
        image_base_path: Optional[str] = None,
    ):
        # Initialize ChromaStore for text/vector data
        try:
            self.chroma_store = ChromaStore(
                persist_dir=chroma_persist_dir or settings.CHROMA_PERSIST_DIR
            )
        except Exception as e:
            raise ConfigurationError(
                f"Failed to initialize ChromaStore: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__}
            ) from e
        
        # Initialize TableStore for tabular data
        try:
            if table_db_path is None:
                # Default to a tables.db file in the storage directory
                storage_dir = getattr(settings, 'DATA_DIR', './data')
                table_db_path = os.path.join(storage_dir, 'tables.db')
            self.table_store = TableStore(db_path=table_db_path)
        except Exception as e:
            raise ConfigurationError(
                f"Failed to initialize TableStore: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__}
            ) from e
        
        # Initialize ImageStore for image data
        try:
            if image_base_path is None:
                # Default to storage directory for images
                storage_dir = getattr(settings, 'DATA_DIR', './data')
                image_base_path = os.path.join(storage_dir, 'images')
            self.image_store = ImageStore(base_path=image_base_path)
        except Exception as e:
            raise ConfigurationError(
                f"Failed to initialize ImageStore: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__}
            ) from e

    # ChromaStore interface methods (for text/vector data) - drop-in replacement
    def add_chunks(self, project_id: str, chunks: List[Any]) -> int:
        """Add text chunks to the ChromaStore."""
        try:
            return self.chroma_store.add_chunks(project_id, chunks)
        except Exception as e:
            raise IngestionError(
                f"Failed to add chunks for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id}
            ) from e

    def query(
        self,
        project_id: str,
        query_text: str,
        top_k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Query text vectors from ChromaStore."""
        try:
            return self.chroma_store.query(project_id, query_text, top_k, where)
        except Exception as e:
            raise RetrievalError(
                f"Failed to query for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id, "query_text": query_text}
            ) from e

    def count(self, project_id: str) -> int:
        """Count text chunks in ChromaStore."""
        try:
            return self.chroma_store.count(project_id)
        except Exception as e:
            raise RetrievalError(
                f"Failed to count chunks for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id}
            ) from e

    def delete_project(self, project_id: str) -> bool:
        """Delete project data from ChromaStore only (to maintain drop-in behavior).
        For complete project removal, use delete_project_all_stores().
        """
        try:
            return self.chroma_store.delete_project(project_id)
        except Exception as e:
            raise IngestionError(
                f"Failed to delete project {project_id} from ChromaStore: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id}
            ) from e

    def list_projects(self) -> List[str]:
        """List projects with text/vector data in ChromaStore."""
        try:
            return self.chroma_store.list_projects()
        except Exception as e:
            raise ConfigurationError(
                f"Failed to list projects: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__}
            ) from e

    def get_or_create_collection(self, project_id: str):
        """Get or create ChromaDB collection for text vectors."""
        try:
            return self.chroma_store.get_or_create_collection(project_id)
        except Exception as e:
            raise ConfigurationError(
                f"Failed to get or create collection for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id}
            ) from e

    # Additional methods for table data
    def add_table(
        self,
        project_id: str,
        table_name: str,
        rows: List[List[Any]],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Add a table to the TableStore."""
        try:
            return self.table_store.add_table(
                project_id, table_name, rows, extra_metadata or {}
            )
        except Exception as e:
            raise IngestionError(
                f"Failed to add table {table_name} for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id, "table_name": table_name}
            ) from e

    def get_table(
        self, project_id: str, table_name: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve a table from the TableStore."""
        try:
            return self.table_store.get_table(project_id, table_name)
        except Exception as e:
            raise RetrievalError(
                f"Failed to get table {table_name} for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id, "table_name": table_name}
            ) from e

    def query_tables_by_content(
        self, project_id: str, query_text: str, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Query tables by content in the TableStore."""
        try:
            return self.table_store.query_by_content(
                project_id, query_text, limit
            )
        except Exception as e:
            raise RetrievalError(
                f"Failed to query tables by content for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id, "query_text": query_text}
            ) from e

    def query_tables_by_metadata(
        self, project_id: str, metadata_filters: Dict[str, Any], limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Query tables by metadata in the TableStore."""
        try:
            return self.table_store.query_by_metadata(
                project_id, metadata_filters, limit
            )
        except Exception as e:
            raise RetrievalError(
                f"Failed to query tables by metadata for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id, "metadata_filters": metadata_filters}
            ) from e

    # Additional methods for image data
    def add_image(
        self,
        project_id: str,
        image_data: bytes,
        metadata: Dict[str, Any],
        image_id: Optional[str] = None,
    ) -> str:
        """Add an image to the ImageStore."""
        try:
            return self.image_store.add_image(
                project_id, image_data, metadata, image_id
            )
        except Exception as e:
            raise IngestionError(
                f"Failed to add image for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id}
            ) from e

    def get_image(
        self, project_id: str, image_id: str
    ) -> Optional[bytes]:
        """Retrieve an image from the ImageStore."""
        try:
            return self.image_store.get_image(project_id, image_id)
        except Exception as e:
            raise RetrievalError(
                f"Failed to get image {image_id} for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id, "image_id": image_id}
            ) from e

    def query_images(
        self, project_id: str, metadata_filters: Dict[str, Any], limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Query images by metadata in the ImageStore."""
        try:
            return self.image_store.query_by_metadata(
                project_id, metadata_filters, limit
            )
        except Exception as e:
            raise RetrievalError(
                f"Failed to query images for project {project_id}: {str(e)}",
                details={"original_error": str(e), "original_error_type": type(e).__name__, "project_id": project_id, "metadata_filters": metadata_filters}
            ) from e

    # Convenience method for complete project deletion
    def delete_project_all_stores(self, project_id: str) -> bool:
        """Delete project data from all stores (ChromaStore, TableStore, ImageStore)."""
        success_chroma = self.chroma_store.delete_project(project_id)
        success_table = self.table_store.delete_project_data(project_id)
        success_image = self.image_store.delete_project_data(project_id)
        return success_chroma and success_table and success_image


# For testing or direct invocation
if __name__ == "__main__":
    # Example usage
    store = HybridStore()
    print("HybridStore initialized successfully")
    print(f"ChromaStore dir: {store.chroma_store.persist_dir}")
    print(f"TableStore db: {getattr(store.table_store, 'db_path', 'unknown')}")
    print(f"ImageStore base: {getattr(store.image_store, 'base_path', 'unknown')}")