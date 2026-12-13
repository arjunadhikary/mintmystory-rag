from __future__ import annotations

import numpy as np
import pytest

from mintmystory_rag.embeddings import BaseEmbedder
from mintmystory_rag.reranker import BaseReranker
from mintmystory_rag.retrieval import (
    cosine_similarities,
    reciprocal_rank_fusion,
    retrieve_chunks,
)
from mintmystory_rag.schemas import Chunk, ChunkInput


class ConceptEmbedder(BaseEmbedder):
    GROUPS = [
        ("pricing", "plan", "cost", "pro", "tokens", "subscription"),
        ("dragon", "ignis", "cinnamon", "mountain", "crusts"),
        ("pdf", "print", "download", "edit"),
    ]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            t = text.lower()
            vec = [1.0 if any(w in t for w in group) else 0.0 for group in self.GROUPS]
            norm = float(np.linalg.norm(vec))
            rows.append([v / norm for v in vec] if norm > 0.0 else vec)
        return np.asarray(rows, dtype=np.float32)


class BoostDragonReranker(BaseReranker):
    def score(self, query: str, documents: list[str]) -> list[float]:
        return [5.0 if "ignis" in doc.lower() else 0.1 for doc in documents]


def _sample_chunks() -> list[Chunk]:
    ts = "2026-12-13T00:00:00Z"
    return [
        ChunkInput(
            doc_id="pricing",
            source_type="site_page",
            title="MintMyStory Pricing",
            url="https://mintmystory.com/pricing",
            section="Author Pro",
            text="Author Pro costs $19.99 per month and includes 500 tokens.",
        ).to_chunk(ts),
        ChunkInput(
            doc_id="story_ignis",
            source_type="story",
            title="Ignis and the Mountain of Golden Cinnamon Crusts",
            url="https://mintmystory.com/story/ignis",
            section="story_catalog",
            text="A friendly dragon named Ignis bakes golden cinnamon crusts.",
        ).to_chunk(ts),
        ChunkInput(
            doc_id="faq_pdf",
            source_type="site_page",
            title="MintMyStory FAQ",
            url="https://mintmystory.com/faq",
            section="Download formats",
            text="Download your completed storybook as a print-ready PDF.",
        ).to_chunk(ts),
    ]


def test_reciprocal_rank_fusion_scores_and_ordering() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]], k=60)
    assert fused[0][0] == "b"
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1][0] == "a"
    assert fused[2][0] == "c"


def test_cosine_similarities_zero_vector_safe() -> None:
    sims = cosine_similarities(
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
    )
    assert sims.tolist() == pytest.approx([1.0, 0.0])


def test_retrieve_modes_and_dense_score_tracking() -> None:
    chunks = _sample_chunks()
    embedder = ConceptEmbedder()

    bm25_res = retrieve_chunks("Author Pro tokens", chunks, mode="bm25", top_k=2)
    assert bm25_res[0].chunk.doc_id == "pricing"
    assert bm25_res[0].dense_score is None

    hybrid_res = retrieve_chunks(
        "How much does a subscription cost?",
        chunks,
        mode="hybrid",
        top_k=2,
        embedder=embedder,
    )
    assert hybrid_res[0].chunk.doc_id == "pricing"
    assert hybrid_res[0].dense_score == pytest.approx(1.0)

    reranked = retrieve_chunks(
        "subscription cost",
        chunks,
        mode="hybrid",
        top_k=2,
        rerank=True,
        embedder=embedder,
        reranker=BoostDragonReranker(),
    )
    assert reranked[0].chunk.doc_id == "story_ignis"
    assert reranked[0].score == pytest.approx(5.0)
