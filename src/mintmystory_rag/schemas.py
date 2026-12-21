from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SourceType = Literal["site_page", "story", "series"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]


def _require_non_empty(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("must not be empty")
    return cleaned


def make_chunk_id(source_type: SourceType, doc_id: str, chunk_index: int) -> str:
    """Deterministic chunk_id so unchanged chunks keep stable IDs across weekly syncs."""
    raw = f"{source_type}|{doc_id}|{chunk_index}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"chk_{digest}"


def compute_content_hash(title: str, section: str, text: str, url: str) -> str:
    """SHA-256 hash used by weekly incremental sync to skip re-embedding unchanged chunks."""
    payload = f"{title.strip()}|{section.strip()}|{url.strip()}|{text.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ChunkInput(BaseModel):
    """Input record for indexing a site page, public story, or public series chunk."""

    doc_id: str = Field(..., min_length=1)
    source_type: SourceType
    chunk_index: int = Field(default=0, ge=0)
    title: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    section: str = Field(default="overview")
    text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("doc_id", "title", "url", "section", "text")
    @classmethod
    def strip_required(cls, v: str) -> str:
        return _require_non_empty(v)

    def to_chunk(self, updated_at: str) -> Chunk:
        return Chunk(
            chunk_id=make_chunk_id(self.source_type, self.doc_id, self.chunk_index),
            doc_id=self.doc_id,
            source_type=self.source_type,
            chunk_index=self.chunk_index,
            title=self.title,
            url=self.url,
            section=self.section,
            text=self.text,
            metadata=self.metadata,
            content_hash=compute_content_hash(self.title, self.section, self.text, self.url),
            updated_at=updated_at,
        )


class Chunk(BaseModel):
    """Persisted searchable chunk stored alongside its dense embedding in SQLite."""

    chunk_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    source_type: SourceType
    chunk_index: int = Field(default=0, ge=0)
    title: str = Field(..., min_length=1)
    url: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    content_hash: str = Field(..., min_length=1)
    updated_at: str = Field(..., min_length=1)


class ScoredChunk(BaseModel):
    """Retrieved chunk paired with its final retrieval/rerank score and dense similarity."""

    chunk: Chunk
    score: float
    dense_score: float | None = None


class RetrieveRequest(BaseModel):
    """Request body for POST /retrieve."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: RetrievalMode = "hybrid"
    rerank: bool = False
    source_types: list[SourceType] | None = None

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        return _require_non_empty(v)


class RetrieveResponse(BaseModel):
    """Response body for POST /retrieve."""

    query: str
    mode: RetrievalMode
    rerank: bool
    results: list[ScoredChunk]


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    rerank: bool = False
    source_types: list[SourceType] | None = None

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        return _require_non_empty(v)


class Citation(BaseModel):
    """Verifiable citation pointing back to a MintMyStory doc page, story, or series."""

    chunk_id: str
    source_type: SourceType
    title: str
    url: str
    section: str
    source_text: str


class AskResponse(BaseModel):
    """Response body for POST /ask."""

    question: str
    answer: str
    grounded: bool
    citations: list[Citation]
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    trace_id: str | None = None


class QueryLogEntry(BaseModel):
    """Structured observability record stored in SQLite for every POST /ask request."""

    trace_id: str
    created_at: str
    question: str
    normalized_question: str
    mode: RetrievalMode
    cache_hit: bool
    top_dense_score: float | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    grounded: bool
    refusal_reason: str | None = None
    llm_model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    answer_preview: str = ""


class AnalyticsSummary(BaseModel):
    """Aggregated quality, cost, and latency metrics returned by GET /admin/analytics."""

    total_queries: int
    grounded_count: int
    refusal_count: int
    refusal_rate: float
    cache_hit_count: int
    cache_hit_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    top_questions: list[dict[str, object]]
    recent_refusals: list[dict[str, object]]
    model_breakdown: dict[str, int]


class SyncRunStats(BaseModel):
    """Audit record for one incremental site or weekly Saturday catalog sync run."""

    run_id: str
    source_type: str
    started_at: str
    finished_at: str
    chunks_added: int
    chunks_updated: int
    chunks_unchanged: int
    chunks_deleted: int
    status: Literal["ok", "error"]
    error_message: str | None = None
