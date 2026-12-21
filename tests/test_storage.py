from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mintmystory_rag.schemas import ChunkInput, QueryLogEntry, SyncRunStats
from mintmystory_rag.storage import SQLiteIndexStore


def test_sqlite_index_store_embeddings_diff_and_sync_runs(tmp_path: Path) -> None:
    store = SQLiteIndexStore(tmp_path / "index.db")

    c_site = ChunkInput(
        doc_id="pricing",
        source_type="site_page",
        chunk_index=0,
        title="Pricing",
        url="https://mintmystory.com/pricing",
        section="Plans",
        text="Starter and Pro plans available.",
    ).to_chunk("2026-12-13T00:00:00Z")

    c_story = ChunkInput(
        doc_id="story-1",
        source_type="story",
        chunk_index=0,
        title="Ignis the Kind Dragon",
        url="https://mintmystory.com/story/ignis",
        section="summary",
        text="A story about Ignis the dragon baking golden cinnamon crusts.",
    ).to_chunk("2026-12-13T00:00:00Z")

    embs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    store.upsert_chunks([c_site, c_story], embeddings=embs)

    assert store.count_by_source_type() == {"site_page": 1, "story": 1}
    hashes = store.get_hashes_by_source_types(["story"])
    assert hashes == {c_story.chunk_id: c_story.content_hash}

    loaded_chunks, loaded_embs = store.load_chunks_and_embeddings(source_types=["story"])
    assert len(loaded_chunks) == 1
    assert loaded_chunks[0].chunk_id == c_story.chunk_id
    assert loaded_embs is not None
    assert loaded_embs.shape == (1, 3)
    assert loaded_embs[0].tolist() == pytest.approx([0.0, 1.0, 0.0])

    deleted = store.delete_chunks([c_site.chunk_id])
    assert deleted == 1
    assert store.count_by_source_type() == {"story": 1}

    run = SyncRunStats(
        run_id="sync_001",
        source_type="catalog",
        started_at="2026-12-13T23:00:00Z",
        finished_at="2026-12-13T23:00:12Z",
        chunks_added=1,
        chunks_updated=0,
        chunks_unchanged=0,
        chunks_deleted=1,
        status="ok",
    )
    store.record_sync_run(run)
    runs = store.list_sync_runs()
    assert len(runs) == 1
    assert runs[0].run_id == "sync_001"


def test_index_version_changes_only_when_chunks_change_and_is_shared(tmp_path: Path) -> None:
    db = tmp_path / "version.db"
    store = SQLiteIndexStore(db)
    other_process_view = SQLiteIndexStore(db)
    assert store.index_version() == "0"

    chunk = ChunkInput(
        doc_id="pricing",
        source_type="site_page",
        chunk_index=0,
        title="Pricing",
        url="https://mintmystory.com/pricing",
        section="Plans",
        text="Starter and Pro plans available.",
    ).to_chunk("2026-12-13T00:00:00Z")

    store.upsert_chunks([chunk], embeddings=np.array([[1.0, 0.0]], dtype=np.float32))
    after_upsert = store.index_version()
    assert after_upsert == "1"
    # A separate store instance (e.g. the sync CLI) sees the same persisted version.
    assert other_process_view.index_version() == after_upsert

    # Deleting nothing must not invalidate caches; deleting a chunk must.
    assert store.delete_chunks(["chk_missing"]) == 0
    assert store.index_version() == after_upsert
    assert store.delete_chunks([chunk.chunk_id]) == 1
    assert store.index_version() == "2"


def test_query_logs_and_analytics_summary(tmp_path: Path) -> None:
    store = SQLiteIndexStore(tmp_path / "analytics.db")
    store.record_query_log(
        QueryLogEntry(
            trace_id="tr_001",
            created_at="2026-12-22T00:00:01+00:00",
            question="What pricing plans does MintMyStory offer?",
            normalized_question="what pricing plans does mintmystory offer",
            mode="dense",
            cache_hit=False,
            top_dense_score=0.81,
            cited_chunk_ids=["chk_1"],
            grounded=True,
            refusal_reason=None,
            llm_model="gemini-3.5-flash-lite",
            prompt_tokens=900,
            completion_tokens=60,
            latency_ms=420.0,
            answer_preview="MintMyStory offers Starter, Creative, and Author packs.",
        )
    )
    store.record_query_log(
        QueryLogEntry(
            trace_id="tr_002",
            created_at="2026-12-22T00:00:02+00:00",
            question="what pricing plans does mintmystory offer",
            normalized_question="what pricing plans does mintmystory offer",
            mode="dense",
            cache_hit=True,
            top_dense_score=None,
            cited_chunk_ids=["chk_1"],
            grounded=True,
            refusal_reason=None,
            llm_model="cache",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0.5,
            answer_preview="MintMyStory offers Starter, Creative, and Author packs.",
        )
    )
    store.record_query_log(
        QueryLogEntry(
            trace_id="tr_003",
            created_at="2026-12-22T00:00:03+00:00",
            question="Who is the founder?",
            normalized_question="who is the founder",
            mode="dense",
            cache_hit=False,
            top_dense_score=0.31,
            cited_chunk_ids=[],
            grounded=False,
            refusal_reason="gate1_low_dense",
            llm_model=None,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=12.0,
            answer_preview="I don't have verified information...",
        )
    )

    summary = store.get_analytics_summary(limit=10)
    assert summary.total_queries == 3
    assert summary.grounded_count == 2
    assert summary.refusal_count == 1
    assert summary.cache_hit_count == 1
    assert summary.total_prompt_tokens == 900
    assert summary.top_questions[0]["count"] == 2
    assert len(summary.recent_refusals) == 1
    assert summary.recent_refusals[0]["question"] == "Who is the founder?"
    assert summary.model_breakdown["cache"] == 1
    assert summary.model_breakdown["gemini-3.5-flash-lite"] == 1
