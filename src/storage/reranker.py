import logging
from typing import Any, Dict, List, Optional
from sentence_transformers import CrossEncoder

from ..config import settings

logger = logging.getLogger(__name__)


class BGEReranker:
    """Cross-Encoder Reranker using target BAAI/bge-reranker-v2-m3 model."""

    _instance: "BGEReranker | None" = None

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.RERANKER_MODEL_NAME
        self.model = None
        try:
            self.model = CrossEncoder(self.model_name)
            logger.info(f"Loaded reranker model: {self.model_name}")
        except Exception as e:
            logger.warning(
                f"Failed to load reranker model '{self.model_name}': {e}. "
                "Falling back to vector similarity ranking."
            )
            self.model = None

    @classmethod
    def get_instance(cls, model_name: Optional[str] = None) -> "BGEReranker":
        if cls._instance is None:
            cls._instance = cls(model_name=model_name)
        return cls._instance

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Reranks candidate chunks given a query using cross-encoder scoring."""
        if not candidates:
            return []

        k = top_k or settings.TOP_K

        if self.model is not None:
            try:
                pairs = [[query, c.get("content", "")] for c in candidates]
                scores = self.model.predict(pairs)
                reranked = []
                for candidate, score in zip(candidates, scores):
                    item = dict(candidate)
                    item["reranker_score"] = float(score)
                    item["rerank_score"] = float(score)
                    reranked.append(item)
                reranked.sort(key=lambda x: x["reranker_score"], reverse=True)
                return reranked[:k]
            except Exception as e:
                logger.warning(f"Reranking prediction failed: {e}")

        # Fallback: rank by vector similarity score
        reranked = []
        for candidate in candidates:
            item = dict(candidate)
            score_val = float(candidate.get("similarity_score", candidate.get("score", 0.0)))
            item["reranker_score"] = score_val
            item["rerank_score"] = score_val
            reranked.append(item)
        reranked.sort(key=lambda x: x["reranker_score"], reverse=True)
        return reranked[:k]
