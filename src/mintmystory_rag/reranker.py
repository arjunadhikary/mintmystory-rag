from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mintmystory_rag.config import Settings


class RerankerError(RuntimeError):
    """Raised when cross-encoder reranking cannot run."""


class BaseReranker(ABC):
    """Scores (query, document) pairs for second-stage reranking."""

    @abstractmethod
    def score(self, query: str, documents: list[str]) -> list[float]:
        """Return one relevance score per document in the same order."""


class CrossEncoderReranker(BaseReranker):
    """Lazy-loaded sentence-transformers CrossEncoder reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RerankerError(
                    "Cross-encoder reranking requires sentence-transformers. "
                    'Install it with: uv pip install -e ".[local]"'
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        model = self._load()
        pairs = [(query, doc) for doc in documents]
        scores = model.predict(pairs)
        return [float(s) for s in scores]


def create_reranker(settings: Settings) -> BaseReranker:
    return CrossEncoderReranker(model_name=settings.reranker_model)
