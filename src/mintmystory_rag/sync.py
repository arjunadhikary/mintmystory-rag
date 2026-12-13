from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np

from mintmystory_rag.embeddings import BaseEmbedder
from mintmystory_rag.schemas import Chunk, ChunkInput, SourceType, SyncRunStats
from mintmystory_rag.storage import SQLiteIndexStore


def chunk_to_embed_text(chunk: Chunk) -> str:
    """Format a chunk consistently for dense embedding and BM25 indexing."""
    return f"{chunk.title} — {chunk.section}. {chunk.text}"


def _embed_in_batches(
    texts: list[str],
    embedder: BaseEmbedder,
    batch_size: int = 64,
) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    batches: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batches.append(embedder.embed_texts(texts[start : start + batch_size]))
    return np.vstack(batches)


def sync_chunks(
    store: SQLiteIndexStore,
    embedder: BaseEmbedder,
    *,
    source_types: Sequence[SourceType],
    incoming_inputs: Sequence[ChunkInput],
    run_label: str,
    batch_size: int = 64,
) -> SyncRunStats:
    """Incrementally sync chunks using SHA-256 content_hash diffing.

    Only new or modified chunks are re-embedded; unchanged chunks are untouched and
    removed items are pruned cleanly. Every run is logged to SQLite `sync_runs`.
    """
    started_at = datetime.now(UTC).isoformat()
    run_id = f"sync_{uuid.uuid4().hex[:10]}"

    try:
        existing_hashes = store.get_hashes_by_source_types(source_types)

        # Deduplicate incoming by chunk_id while preserving order
        incoming_by_id: dict[str, Chunk] = {}
        for item in incoming_inputs:
            chunk = item.to_chunk(updated_at=started_at)
            incoming_by_id[chunk.chunk_id] = chunk

        to_embed: list[Chunk] = []
        added = 0
        updated = 0
        unchanged = 0

        for cid, chunk in incoming_by_id.items():
            prev_hash = existing_hashes.get(cid)
            if prev_hash is None:
                added += 1
                to_embed.append(chunk)
            elif prev_hash != chunk.content_hash:
                updated += 1
                to_embed.append(chunk)
            else:
                unchanged += 1

        stale_ids = [cid for cid in existing_hashes if cid not in incoming_by_id]

        if to_embed:
            texts = [chunk_to_embed_text(c) for c in to_embed]
            embeddings = _embed_in_batches(texts, embedder, batch_size=batch_size)
            store.upsert_chunks(to_embed, embeddings=embeddings)

        deleted = store.delete_chunks(stale_ids)
        finished_at = datetime.now(UTC).isoformat()

        stats = SyncRunStats(
            run_id=run_id,
            source_type=run_label,
            started_at=started_at,
            finished_at=finished_at,
            chunks_added=added,
            chunks_updated=updated,
            chunks_unchanged=unchanged,
            chunks_deleted=deleted,
            status="ok",
        )
        store.record_sync_run(stats)
        return stats
    except Exception as exc:
        finished_at = datetime.now(UTC).isoformat()
        stats = SyncRunStats(
            run_id=run_id,
            source_type=run_label,
            started_at=started_at,
            finished_at=finished_at,
            chunks_added=0,
            chunks_updated=0,
            chunks_unchanged=0,
            chunks_deleted=0,
            status="error",
            error_message=str(exc),
        )
        store.record_sync_run(stats)
        raise
