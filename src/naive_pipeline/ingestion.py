"""
Naive Pipeline Ingestion: Simple linear text extraction and chunking.
Loads TXT, MD, and PDF documents and splits them into character chunks.
"""
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import settings
from ..storage.chroma_store import ChromaStore


class LoadedDocument:
    """Represents an extracted document with content and metadata."""
    def __init__(self, content: str, metadata: Dict[str, Any]):
        self.content = content
        self.metadata = metadata

    def __repr__(self) -> str:
        return f"<LoadedDocument source={self.metadata.get('source')} chars={len(self.content)}>"


class DocumentChunk:
    """Represents a text chunk with metadata."""
    def __init__(self, content: str, metadata: Dict[str, Any], chunk_id: Optional[str] = None):
        self.content = content
        self.metadata = metadata
        self.chunk_id = chunk_id or f"{metadata.get('source', 'doc')}_{metadata.get('chunk_index', 0)}"

    def __repr__(self) -> str:
        return f"<DocumentChunk id={self.chunk_id} len={len(self.content)}>"


class DocumentLoader:
    """Loads documents from various formats: PDF, TXT, MD."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

    @classmethod
    def load_file(cls, file_path: str | Path, extra_metadata: Optional[Dict[str, Any]] = None) -> List[LoadedDocument]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format '{ext}'. Supported: {cls.SUPPORTED_EXTENSIONS}")

        metadata_base = {
            "source": str(path.name),
            "file_path": str(path.resolve()),
            "file_type": ext.lstrip("."),
            "file_size": path.stat().st_size,
            "loaded_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra_metadata:
            metadata_base.update(extra_metadata)

        if ext in {".txt", ".md"}:
            return cls._load_text_file(path, metadata_base)
        elif ext == ".pdf":
            return cls._load_pdf_file(path, metadata_base)
        else:
            raise ValueError(f"No handler for extension: {ext}")

    @classmethod
    def load_text(cls, text: str, source_name: str = "raw_text", extra_metadata: Optional[Dict[str, Any]] = None) -> List[LoadedDocument]:
        metadata = {
            "source": source_name,
            "file_type": "text",
            "file_size": len(text.encode("utf-8")),
            "loaded_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        return [LoadedDocument(content=text, metadata=metadata)]

    @classmethod
    def _load_text_file(cls, path: Path, metadata_base: Dict[str, Any]) -> List[LoadedDocument]:
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1")
        return [LoadedDocument(content=content, metadata=metadata_base)]

    @classmethod
    def _load_pdf_file(cls, path: Path, metadata_base: Dict[str, Any]) -> List[LoadedDocument]:
        reader = PdfReader(str(path))
        docs = []
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if not text.strip():
                continue
            meta = dict(metadata_base)
            meta["page"] = page_idx + 1
            meta["total_pages"] = len(reader.pages)
            docs.append(LoadedDocument(content=text, metadata=meta))
        return docs


class DocumentChunker:
    """Splits loaded documents using RecursiveCharacterTextSplitter and enriches metadata."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=separators or ["\n\n", "\n", " ", ""],
        )

    def split_documents(
        self,
        documents: List[LoadedDocument],
        project_id: str = "default",
    ) -> List[DocumentChunk]:
        all_chunks: List[DocumentChunk] = []

        for doc in documents:
            texts = self.splitter.split_text(doc.content)
            total = len(texts)
            timestamp = datetime.now(timezone.utc).isoformat()

            for idx, text in enumerate(texts):
                meta = dict(doc.metadata)
                meta.update({
                    "project_id": project_id,
                    "chunk_index": idx,
                    "total_chunks": total,
                    "chunk_created_at": timestamp,
                    "char_count": len(text),
                })
                source_safe = str(meta.get("source", "doc")).replace(" ", "_").replace("/", "_").replace("\\", "_")
                page_suffix = f"_p{meta.get('page')}" if "page" in meta else ""
                chunk_id = f"{project_id}_{source_safe}{page_suffix}_chunk_{idx}"

                all_chunks.append(DocumentChunk(content=text, metadata=meta, chunk_id=chunk_id))

        return all_chunks


class NaiveIngestion:
    """Linear, non-agentic document ingestion into ChromaDB."""

    def __init__(self, store: Optional[ChromaStore] = None):
        self.store = store or ChromaStore()
        self.chunker = DocumentChunker()

    def ingest_file(self, project_id: str, file_path: str | Path) -> Dict[str, Any]:
        docs = DocumentLoader.load_file(file_path)
        chunks = self.chunker.split_documents(docs, project_id=project_id)
        count = self.store.add_chunks(project_id, chunks)
        return {
            "status": "success",
            "project_id": project_id,
            "chunks_stored": count,
            "total_chunks": self.store.count(project_id),
        }

    def ingest_text(self, project_id: str, text: str, source_name: str = "raw_text") -> Dict[str, Any]:
        docs = DocumentLoader.load_text(text, source_name=source_name)
        chunks = self.chunker.split_documents(docs, project_id=project_id)
        count = self.store.add_chunks(project_id, chunks)
        return {
            "status": "success",
            "project_id": project_id,
            "chunks_stored": count,
            "total_chunks": self.store.count(project_id),
        }
