from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from mintmystory_rag.embeddings import BaseEmbedder, l2_normalize
from mintmystory_rag.reranker import BaseReranker
from mintmystory_rag.schemas import Chunk, RetrievalMode, ScoredChunk
from mintmystory_rag.sync import chunk_to_embed_text


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine_similarities(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between one query vector and a matrix of document vectors."""
    if doc_matrix.size == 0:
        return np.empty((0,), dtype=np.float32)
    q = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(-1))
    docs = l2_normalize(np.asarray(doc_matrix, dtype=np.float32))
    return docs @ q


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists via Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    if k <= 0:
        raise ValueError("rrf k must be positive")
    scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, doc_id in enumerate(ranked_ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _rank_bm25(query: str, chunks: Sequence[Chunk]) -> list[tuple[str, float]]:
    corpus_tokens = [tokenize(chunk_to_embed_text(c)) for c in chunks]
    query_tokens = tokenize(query)
    if not query_tokens or all(not doc for doc in corpus_tokens):
        return [(c.chunk_id, 0.0) for c in chunks]

    bm25 = BM25Okapi(corpus_tokens)
    raw_scores = bm25.get_scores(query_tokens)
    scored = [(chunks[i].chunk_id, float(raw_scores[i])) for i in range(len(chunks))]
    return sorted(scored, key=lambda item: (-item[1], item[0]))


def _rank_dense(
    query: str,
    chunks: Sequence[Chunk],
    embedder: BaseEmbedder,
    *,
    chunk_embeddings: np.ndarray | None = None,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    if chunk_embeddings is None:
        doc_matrix = embedder.embed_texts([chunk_to_embed_text(c) for c in chunks])
    else:
        doc_matrix = chunk_embeddings

    query_vec = embedder.embed_texts([query])[0]
    sims = cosine_similarities(query_vec, doc_matrix)
    dense_map = {chunks[i].chunk_id: float(sims[i]) for i in range(len(chunks))}
    ranked = sorted(dense_map.items(), key=lambda item: (-item[1], item[0]))
    return ranked, dense_map


def retrieve_chunks(
    query: str,
    chunks: Sequence[Chunk],
    *,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
    embedder: BaseEmbedder | None = None,
    reranker: BaseReranker | None = None,
    rrf_k: int = 60,
    chunk_embeddings: np.ndarray | None = None,
) -> list[ScoredChunk]:
    """Retrieve top-k chunks via BM25, dense, or hybrid (RRF) + optional cross-encoder rerank."""
    if not chunks:
        return []

    chunk_by_id = {c.chunk_id: c for c in chunks}
    dense_map: dict[str, float] = {}

    if mode == "bm25":
        ranked = _rank_bm25(query, chunks)
    elif mode == "dense":
        if embedder is None:
            raise ValueError("dense retrieval requires an embedder")
        ranked, dense_map = _rank_dense(query, chunks, embedder, chunk_embeddings=chunk_embeddings)
    elif mode == "hybrid":
        if embedder is None:
            raise ValueError("hybrid retrieval requires an embedder")
        bm25_ranked = _rank_bm25(query, chunks)
        dense_ranked, dense_map = _rank_dense(
            query, chunks, embedder, chunk_embeddings=chunk_embeddings
        )
        ranked = reciprocal_rank_fusion(
            [
                [cid for cid, _ in bm25_ranked],
                [cid for cid, _ in dense_ranked],
            ],
            k=rrf_k,
        )
    else:
        raise ValueError(f"Unsupported retrieval mode: {mode!r}")

    if rerank:
        if reranker is None:
            raise ValueError("rerank=True requires a reranker")
        candidate_limit = max(top_k * 3, 20)
        candidates = [chunk_by_id[cid] for cid, _ in ranked[:candidate_limit]]
        rerank_scores = reranker.score(query, [chunk_to_embed_text(c) for c in candidates])
        reranked = sorted(
            zip(candidates, rerank_scores, strict=True),
            key=lambda item: (-item[1], item[0].chunk_id),
        )
        return [
            ScoredChunk(
                chunk=chunk,
                score=score,
                dense_score=dense_map.get(chunk.chunk_id),
            )
            for chunk, score in reranked[:top_k]
        ]

    return [
        ScoredChunk(
            chunk=chunk_by_id[cid],
            score=score,
            dense_score=dense_map.get(cid),
        )
        for cid, score in ranked[:top_k]
    ]
