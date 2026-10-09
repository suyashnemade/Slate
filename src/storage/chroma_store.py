from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings

from typing import TYPE_CHECKING
from ..config import settings
from .embeddings import EmbeddingService

if TYPE_CHECKING:
    from ..naive_pipeline.ingestion import DocumentChunk


class SearchResult:
    def __init__(
        self,
        chunk_id: str,
        content: str,
        metadata: Dict[str, Any],
        distance: float,
        similarity_score: float,
    ):
        self.chunk_id = chunk_id
        self.content = content
        self.metadata = metadata
        self.distance = distance
        self.similarity_score = similarity_score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "metadata": self.metadata,
            "distance": round(self.distance, 4),
            "similarity_score": round(self.similarity_score, 4),
        }

    def __repr__(self) -> str:
        return f"<SearchResult id={self.chunk_id} score={self.similarity_score:.3f}>"


class ChromaStore:
    """Manages persistent ChromaDB vector storage with a single collection per project."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
    ):
        self.persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.embedding_service = embedding_service or EmbeddingService.get_instance()
        self.embedding_fn = self.embedding_service.get_chroma_embedding_function()

    def _collection_name(self, project_id: str) -> str:
        # ChromaDB collection names must be 3-63 chars, alphanumeric with hyphens/underscores
        clean_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in project_id)
        return f"project_{clean_id}"

    def get_or_create_collection(self, project_id: str):
        col_name = self._collection_name(project_id)
        return self.client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_fn,
        )

    def add_chunks(self, project_id: str, chunks: List[Any]) -> int:
        if not chunks:
            return 0

        collection = self.get_or_create_collection(project_id)

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # Chroma upsert avoids duplicates if chunk_id already exists
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        project_id: str,
        query_text: str,
        top_k: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        k = top_k or settings.TOP_K
        collection = self.get_or_create_collection(project_id)

        count = collection.count()
        if count == 0:
            return []

        limit = min(k, count)

        query_args: Dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": limit,
        }
        if where:
            query_args["where"] = where

        results = collection.query(**query_args)

        search_results: List[SearchResult] = []
        if results and results["ids"] and len(results["ids"][0]) > 0:
            ids = results["ids"][0]
            docs = results["documents"][0] if results.get("documents") else [""] * len(ids)
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(ids)
            distances = results["distances"][0] if results.get("distances") else [0.0] * len(ids)

            for cid, doc, meta, dist in zip(ids, docs, metas, distances):
                # Cosine distance in Chroma is in [0, 2], where 0 is identical
                sim_score = max(0.0, 1.0 - dist)
                search_results.append(
                    SearchResult(
                        chunk_id=cid,
                        content=doc,
                        metadata=meta,
                        distance=dist,
                        similarity_score=sim_score,
                    )
                )

        return search_results

    def count(self, project_id: str) -> int:
        collection = self.get_or_create_collection(project_id)
        return collection.count()

    def delete_project(self, project_id: str) -> bool:
        col_name = self._collection_name(project_id)
        try:
            self.client.delete_collection(name=col_name)
            return True
        except Exception:
            return False

    def list_projects(self) -> List[str]:
        cols = self.client.list_collections()
        prefix = "project_"
        return [c.name[len(prefix):] for c in cols if c.name.startswith(prefix)]
