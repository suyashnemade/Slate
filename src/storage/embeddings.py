from typing import List, Union
from sentence_transformers import SentenceTransformer
import chromadb.utils.embedding_functions as ef
from PIL import Image

from ..config import settings


class EmbeddingService:
    """Wrapper around sentence-transformers models for vector embedding generation."""

    _instance: "EmbeddingService | None" = None

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self.model = SentenceTransformer(self.model_name)

    @classmethod
    def get_instance(cls, model_name: str | None = None) -> "EmbeddingService":
        if cls._instance is None:
            cls._instance = cls(model_name=model_name)
        return cls._instance

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        embedding = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        return embedding.tolist()

    def get_chroma_embedding_function(self):
        """Returns a cached ChromaDB SentenceTransformerEmbeddingFunction sharing the in-memory model."""
        if not hasattr(self, "_chroma_ef") or self._chroma_ef is None:
            self._chroma_ef = ef.SentenceTransformerEmbeddingFunction(
                model_name=self.model_name,
                normalize_embeddings=True
            )
            self._chroma_ef._model = self.model
        return self._chroma_ef


class CLIPEmbeddingService:
    """Wrapper around CLIP model for multimodal image and text embeddings."""

    _instance: "CLIPEmbeddingService | None" = None

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or getattr(settings, "CLIP_MODEL_NAME", "clip-ViT-B-32")
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception:
            # Lightweight fallback if CLIP weights cannot be loaded
            self.model = None

    @classmethod
    def get_instance(cls, model_name: str | None = None) -> "CLIPEmbeddingService":
        if cls._instance is None:
            cls._instance = cls(model_name=model_name)
        return cls._instance

    def embed_image(self, image_input: Union[str, Image.Image]) -> List[float]:
        if self.model is not None:
            try:
                img = Image.open(image_input) if isinstance(image_input, str) else image_input
                emb = self.model.encode(img, convert_to_numpy=True, normalize_embeddings=True)
                return emb.tolist()
            except Exception:
                pass
        return [0.0] * 512

    def embed_text(self, text: str) -> List[float]:
        if self.model is not None:
            try:
                emb = self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
                return emb.tolist()
            except Exception:
                pass
        return [0.0] * 512
