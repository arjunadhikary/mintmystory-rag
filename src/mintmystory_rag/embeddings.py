from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
import numpy as np

from mintmystory_rag.config import Settings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when text embeddings cannot be produced."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization with zero-vector protection."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return arr / safe_norms


class BaseEmbedder(ABC):
    """Provider-agnostic text embedding interface."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (len(texts), dim)."""


class GeminiEmbedder(BaseEmbedder):
    """Calls Google Gemini batchEmbedContents REST API (supports Matryoshka output_dim)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    MAX_BATCH = 100

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dim: int | None = 768,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiEmbedder requires a non-empty api_key")
        self.api_key = api_key
        self.model = model
        self.output_dim = output_dim
        self.timeout = timeout

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        url = f"{self.BASE_URL}/models/{self.model}:batchEmbedContents"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        requests_payload: list[dict[str, Any]] = []
        for text in texts:
            item: dict[str, Any] = {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": text}]},
            }
            if self.output_dim:
                item["outputDimensionality"] = self.output_dim
            requests_payload.append(item)

        backoffs = (0.0, 15.0, 30.0, 60.0)
        data: dict[str, Any] = {}
        last_exc: Exception | None = None
        for wait in backoffs:
            if wait > 0:
                logger.warning("Gemini embeddings rate-limited; retrying in %.0fs...", wait)
                time.sleep(wait)
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        url,
                        json={"requests": requests_payload},
                        headers=headers,
                    )
                    if response.status_code in (429, 503) and wait < backoffs[-1]:
                        last_exc = httpx.HTTPStatusError(
                            f"HTTP {response.status_code}",
                            request=response.request,
                            response=response,
                        )
                        continue
                    response.raise_for_status()
                    data = response.json()
                    break
            except httpx.HTTPError as exc:
                last_exc = exc
                if wait == backoffs[-1]:
                    raise EmbeddingError(f"Gemini embeddings request failed: {exc}") from exc
        else:
            raise EmbeddingError(f"Gemini embeddings request failed: {last_exc}")

        embeddings = data.get("embeddings") or []
        if len(embeddings) != len(texts):
            raise EmbeddingError(
                f"Expected {len(texts)} embeddings from Gemini, got {len(embeddings)}"
            )
        matrix = np.asarray([e["values"] for e in embeddings], dtype=np.float32)
        return l2_normalize(matrix)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        batches = [
            self._embed_batch(texts[i : i + self.MAX_BATCH])
            for i in range(0, len(texts), self.MAX_BATCH)
        ]
        return np.vstack(batches)


class LocalSentenceTransformerEmbedder(BaseEmbedder):
    """Lazy-loaded local sentence-transformers embedder used as a zero-API fallback."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError(
                    "Local fallback requires sentence-transformers. "
                    'Install it with: uv pip install -e ".[local]"'
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._load()
        vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


class FallbackEmbedder(BaseEmbedder):
    """Tries a primary embedder (Gemini API) and falls back to local on failure."""

    def __init__(self, primary: BaseEmbedder, fallback: BaseEmbedder) -> None:
        self.primary = primary
        self.fallback = fallback

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        try:
            return self.primary.embed_texts(texts)
        except EmbeddingError as exc:
            logger.warning("Primary embedder failed (%s); falling back to local embedder.", exc)
            return self.fallback.embed_texts(texts)


def create_embedder(settings: Settings) -> BaseEmbedder:
    """Build the configured embedder with automatic Gemini -> local fallback."""
    local = LocalSentenceTransformerEmbedder(model_name=settings.local_embed_model)
    api_key = settings.gemini_embed_api_key or (
        settings.llm_api_key if settings.llm_provider == "gemini" else ""
    )
    if settings.embedding_provider == "gemini" and api_key:
        primary = GeminiEmbedder(
            api_key=api_key,
            model=settings.gemini_embed_model,
            output_dim=settings.gemini_embed_dim,
        )
        return FallbackEmbedder(primary=primary, fallback=local)
    return local
