from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from mintmystory_rag.schemas import (
    AnalyticsSummary,
    Chunk,
    QueryLogEntry,
    SourceType,
    SyncRunStats,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding BLOB,
    embedding_dim INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_source_type ON chunks (source_type);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS sync_runs (
    run_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    chunks_added INTEGER NOT NULL,
    chunks_updated INTEGER NOT NULL,
    chunks_unchanged INTEGER NOT NULL,
    chunks_deleted INTEGER NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS query_logs (
    trace_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    normalized_question TEXT NOT NULL,
    mode TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    top_dense_score REAL,
    cited_chunk_ids_json TEXT NOT NULL,
    grounded INTEGER NOT NULL,
    refusal_reason TEXT,
    llm_model TEXT,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    answer_preview TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created_at ON query_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_norm_q ON query_logs (normalized_question);
"""


def _bump_index_version(conn: sqlite3.Connection) -> None:
    """Increment the persisted index version inside the caller's transaction."""
    conn.execute(
        """
        INSERT INTO index_meta (key, value) VALUES ('version', 1)
        ON CONFLICT(key) DO UPDATE SET value = value + 1
        """
    )


class SQLiteIndexStore:
    """SQLite persistence for searchable chunks, float32 embeddings, and weekly sync logs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def get_hashes_by_source_types(self, source_types: Sequence[SourceType]) -> dict[str, str]:
        """Return {chunk_id: content_hash} for incremental diffing during sync."""
        if not source_types:
            return {}
        placeholders = ",".join("?" for _ in source_types)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT chunk_id, content_hash FROM chunks WHERE source_type IN ({placeholders})",
                tuple(source_types),
            ).fetchall()
        return {str(row["chunk_id"]): str(row["content_hash"]) for row in rows}

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray | None = None,
    ) -> None:
        """Insert or update chunks along with their float32 dense embeddings."""
        if not chunks:
            return
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("embeddings length must match chunks length")

        rows: list[tuple[object, ...]] = []
        for idx, c in enumerate(chunks):
            emb_blob: bytes | None = None
            emb_dim = 0
            if embeddings is not None:
                vec = np.asarray(embeddings[idx], dtype=np.float32).reshape(-1)
                emb_blob = vec.tobytes()
                emb_dim = int(vec.shape[0])
            rows.append(
                (
                    c.chunk_id,
                    c.doc_id,
                    c.source_type,
                    c.chunk_index,
                    c.title,
                    c.url,
                    c.section,
                    c.text,
                    json.dumps(c.metadata, ensure_ascii=False),
                    c.content_hash,
                    emb_blob,
                    emb_dim,
                    c.updated_at,
                )
            )

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, source_type, chunk_index, title, url, section,
                    text, metadata_json, content_hash, embedding, embedding_dim, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    source_type = excluded.source_type,
                    chunk_index = excluded.chunk_index,
                    title = excluded.title,
                    url = excluded.url,
                    section = excluded.section,
                    text = excluded.text,
                    metadata_json = excluded.metadata_json,
                    content_hash = excluded.content_hash,
                    embedding = excluded.embedding,
                    embedding_dim = excluded.embedding_dim,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
            _bump_index_version(conn)

    def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        if not chunk_ids:
            return 0
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as conn:
            cur = conn.execute(
                f"DELETE FROM chunks WHERE chunk_id IN ({placeholders})",
                tuple(chunk_ids),
            )
            deleted = int(cur.rowcount)
            if deleted > 0:
                _bump_index_version(conn)
            return deleted

    def load_chunks_and_embeddings(
        self,
        source_types: Sequence[SourceType] | None = None,
    ) -> tuple[list[Chunk], np.ndarray | None]:
        """Load chunks and float32 embedding matrix (or None if any embedding is missing)."""
        query = (
            "SELECT chunk_id, doc_id, source_type, chunk_index, title, url, section, "
            "text, metadata_json, content_hash, embedding, embedding_dim, updated_at FROM chunks"
        )
        params: tuple[object, ...] = ()
        if source_types:
            placeholders = ",".join("?" for _ in source_types)
            query += f" WHERE source_type IN ({placeholders})"
            params = tuple(source_types)
        query += " ORDER BY source_type ASC, doc_id ASC, chunk_index ASC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        chunks: list[Chunk] = []
        vectors: list[np.ndarray] = []
        all_have_embeddings = bool(rows)
        expected_dim: int | None = None

        for row in rows:
            chunks.append(
                Chunk(
                    chunk_id=str(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    source_type=row["source_type"],
                    chunk_index=int(row["chunk_index"]),
                    title=str(row["title"]),
                    url=str(row["url"]),
                    section=str(row["section"]),
                    text=str(row["text"]),
                    metadata=json.loads(str(row["metadata_json"])),
                    content_hash=str(row["content_hash"]),
                    updated_at=str(row["updated_at"]),
                )
            )
            blob = row["embedding"]
            dim = int(row["embedding_dim"])
            if blob is None or dim <= 0:
                all_have_embeddings = False
            elif all_have_embeddings:
                if expected_dim is None:
                    expected_dim = dim
                if dim != expected_dim:
                    all_have_embeddings = False
                else:
                    vectors.append(np.frombuffer(blob, dtype=np.float32).copy())

        matrix = np.vstack(vectors) if (all_have_embeddings and vectors) else None
        return chunks, matrix

    def count_by_source_type(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT source_type, COUNT(*) AS cnt FROM chunks GROUP BY source_type"
            ).fetchall()
        return {str(row["source_type"]): int(row["cnt"]) for row in rows}

    def index_version(self) -> str:
        """Return a counter that changes whenever any chunk is added, updated or deleted.

        It is persisted in SQLite, so a sync run from another process (CLI or cron) also
        invalidates caches held by the API process.
        """
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM index_meta WHERE key = 'version'").fetchone()
        return str(int(row["value"])) if row is not None else "0"

    def record_sync_run(self, stats: SyncRunStats) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sync_runs (
                    run_id, source_type, started_at, finished_at,
                    chunks_added, chunks_updated, chunks_unchanged, chunks_deleted,
                    status, error_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stats.run_id,
                    stats.source_type,
                    stats.started_at,
                    stats.finished_at,
                    stats.chunks_added,
                    stats.chunks_updated,
                    stats.chunks_unchanged,
                    stats.chunks_deleted,
                    stats.status,
                    stats.error_message,
                ),
            )

    def list_sync_runs(self, limit: int = 10) -> list[SyncRunStats]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sync_runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [SyncRunStats(**dict(row)) for row in rows]

    def record_query_log(self, entry: QueryLogEntry) -> None:
        """Persist a single /ask trace record for quality monitoring and eval curation."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_logs (
                    trace_id, created_at, question, normalized_question, mode,
                    cache_hit, top_dense_score, cited_chunk_ids_json, grounded,
                    refusal_reason, llm_model, prompt_tokens, completion_tokens,
                    latency_ms, answer_preview
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.trace_id,
                    entry.created_at,
                    entry.question,
                    entry.normalized_question,
                    entry.mode,
                    int(entry.cache_hit),
                    entry.top_dense_score,
                    json.dumps(entry.cited_chunk_ids),
                    int(entry.grounded),
                    entry.refusal_reason,
                    entry.llm_model,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.latency_ms,
                    entry.answer_preview,
                ),
            )

    def get_analytics_summary(self, *, limit: int = 20) -> AnalyticsSummary:
        """Aggregate query volume, refusal rate, cache hits, latency, and top/refused queries."""
        clamped = max(1, min(limit, 100))
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(SUM(CASE WHEN grounded = 1 THEN 1 ELSE 0 END), 0) AS grounded_count,
                    COALESCE(SUM(CASE WHEN grounded = 0 THEN 1 ELSE 0 END), 0) AS refusal_count,
                    COALESCE(SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END), 0) AS cache_hit_count,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens
                FROM query_logs
                """
            ).fetchone()

            latencies = [
                float(r["latency_ms"])
                for r in conn.execute("SELECT latency_ms FROM query_logs ORDER BY latency_ms ASC")
            ]

            top_rows = conn.execute(
                """
                SELECT
                    normalized_question,
                    MAX(question) AS sample_question,
                    COUNT(*) AS count,
                    SUM(CASE WHEN grounded = 0 THEN 1 ELSE 0 END) AS refusals
                FROM query_logs
                GROUP BY normalized_question
                ORDER BY count DESC, MAX(created_at) DESC
                LIMIT ?
                """,
                (clamped,),
            ).fetchall()

            refusal_rows = conn.execute(
                """
                SELECT trace_id, created_at, question, top_dense_score, refusal_reason
                FROM query_logs
                WHERE grounded = 0
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (clamped,),
            ).fetchall()

            model_rows = conn.execute(
                """
                SELECT COALESCE(llm_model, 'none') AS model, COUNT(*) AS cnt
                FROM query_logs
                GROUP BY COALESCE(llm_model, 'none')
                """
            ).fetchall()

        total = int(agg["total_queries"]) if agg else 0
        grounded = int(agg["grounded_count"]) if agg else 0
        refusals = int(agg["refusal_count"]) if agg else 0
        cache_hits = int(agg["cache_hit_count"]) if agg else 0
        avg_lat = float(agg["avg_latency_ms"]) if agg else 0.0
        p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0

        return AnalyticsSummary(
            total_queries=total,
            grounded_count=grounded,
            refusal_count=refusals,
            refusal_rate=round(refusals / total, 4) if total else 0.0,
            cache_hit_count=cache_hits,
            cache_hit_rate=round(cache_hits / total, 4) if total else 0.0,
            avg_latency_ms=round(avg_lat, 2),
            p95_latency_ms=round(p95_lat, 2),
            total_prompt_tokens=int(agg["total_prompt_tokens"]) if agg else 0,
            total_completion_tokens=int(agg["total_completion_tokens"]) if agg else 0,
            top_questions=[
                {
                    "question": str(r["sample_question"]),
                    "normalized": str(r["normalized_question"]),
                    "count": int(r["count"]),
                    "refusals": int(r["refusals"]),
                }
                for r in top_rows
            ],
            recent_refusals=[
                {
                    "trace_id": str(r["trace_id"]),
                    "created_at": str(r["created_at"]),
                    "question": str(r["question"]),
                    "top_dense_score": (
                        round(float(r["top_dense_score"]), 4)
                        if r["top_dense_score"] is not None
                        else None
                    ),
                    "refusal_reason": r["refusal_reason"],
                }
                for r in refusal_rows
            ],
            model_breakdown={str(r["model"]): int(r["cnt"]) for r in model_rows},
        )
