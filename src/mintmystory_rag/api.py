from __future__ import annotations

import hmac
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from mintmystory_rag.catalog_connector import CatalogSyncError, fetch_public_catalog_chunks
from mintmystory_rag.config import Settings, get_settings
from mintmystory_rag.embeddings import BaseEmbedder, EmbeddingError, create_embedder
from mintmystory_rag.llm import (
    BaseLLMClient,
    FallbackLLMClient,
    LLMClientError,
    create_llm_client,
)
from mintmystory_rag.qa import answer_question_with_meta, match_conversational_reply
from mintmystory_rag.reranker import BaseReranker, RerankerError, create_reranker
from mintmystory_rag.retrieval import retrieve_chunks
from mintmystory_rag.schemas import (
    AnalyticsSummary,
    AskRequest,
    AskResponse,
    QueryLogEntry,
    RetrieveRequest,
    RetrieveResponse,
    SyncRunStats,
)
from mintmystory_rag.storage import SQLiteIndexStore
from mintmystory_rag.sync import sync_chunks
from mintmystory_rag.tracing import emit_langfuse_trace

DEMO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MintMyStory Assistant — Live RAG Demo</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           max-width: 780px; margin: 2rem auto; padding: 0 1rem; color: #18181b; }
    h1 { font-size: 1.5rem; margin-bottom: 0.25rem; }
    p.sub { color: #52525b; margin-top: 0; font-size: 0.95rem; }
    form { display: flex; gap: 0.5rem; margin: 1.25rem 0; }
    input { flex: 1; padding: 0.7rem 0.9rem; border: 1px solid #d4d4d8; border-radius: 8px;
            font-size: 1rem; }
    button { padding: 0.7rem 1.2rem; background: #18181b; color: #fff; border: 0;
             border-radius: 8px; cursor: pointer; font-weight: 600; }
    button:disabled { opacity: 0.5; cursor: default; }
    .samples { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 1rem; }
    .chip { background: #f4f4f5; border: 1px solid #e4e4e7; border-radius: 999px;
            padding: 0.3rem 0.7rem; font-size: 0.85rem; cursor: pointer; color: #27272a; }
    .card { border: 1px solid #e4e4e7; border-radius: 10px; padding: 1rem; margin-top: 1rem;
            background: #fafafa; }
    .badge { display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px;
             font-size: 0.75rem; font-weight: 600; margin-bottom: 0.5rem; }
    .ok { background: #dcfce7; color: #166534; }
    .refused { background: #fef3c7; color: #92400e; }
    .cite { margin-top: 0.6rem; padding: 0.55rem 0.75rem; background: #fff;
            border: 1px solid #e4e4e7; border-radius: 8px; font-size: 0.85rem; }
    .cite a { color: #2563eb; text-decoration: none; font-weight: 600; }
    .meta { color: #71717a; font-size: 0.8rem; margin-top: 0.75rem; }
  </style>
</head>
<body>
  <h1>MintMyStory Knowledge &amp; Catalog Assistant</h1>
  <p class="sub">
    Hybrid RAG (BM25 + Dense + RRF) over MintMyStory docs, pricing, public stories &amp; series.
  </p>
  <div class="samples">
    <span class="chip" onclick="askSample('What pricing plans does MintMyStory offer?')">
      Pricing plans
    </span>
    <span class="chip" onclick="askSample('Do you have a story about a dragon and cinnamon?')">
      Dragon story
    </span>
    <span class="chip" onclick="askSample('Can I edit my story and download a PDF to print?')">
      PDF &amp; editing
    </span>
    <span class="chip" onclick="askSample('What is the weather on Mars today?')">
      Out-of-scope (refusal)
    </span>
  </div>
  <form id="f">
    <input id="q" placeholder="Ask about pricing, features, stories, or series..." required />
    <button id="btn" type="submit">Ask</button>
  </form>
  <div id="out"></div>
  <script>
    const q = document.getElementById('q');
    const out = document.getElementById('out');
    const btn = document.getElementById('btn');
    function askSample(text) { q.value = text; document.getElementById('f').requestSubmit(); }
    document.getElementById('f').addEventListener('submit', async (e) => {
      e.preventDefault();
      btn.disabled = true;
      out.innerHTML = '<div class="card">Searching MintMyStory index...</div>';
      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q.value, top_k: 5, mode: 'hybrid' })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Request failed');
        const badge = data.grounded
          ? '<span class="badge ok">Grounded</span>'
          : '<span class="badge refused">Refused (not in index)</span>';
        const cites = (data.citations || []).map(c =>
          `<div class="cite"><a href="${c.url}" target="_blank" rel="noopener">${c.title}</a> ` +
          `<span style="color:#71717a">[${c.source_type} · ${c.section}]</span><br/>` +
          `<span>${c.source_text}</span></div>`
        ).join('');
        out.innerHTML = `<div class="card">${badge}<div>${data.answer}</div>${cites}` +
          `<div class="meta">Latency: ${Math.round(data.latency_ms)} ms · ` +
          `Tokens: ${data.prompt_tokens} in / ${data.completion_tokens} out</div></div>`;
      } catch (err) {
        out.innerHTML = `<div class="card">Error: ${err.message}</div>`;
      } finally {
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


logger = logging.getLogger(__name__)

CacheKey = tuple[str, str, str, int, bool, tuple[str, ...]]

# Starter questions offered by the chat widget (apps/web StoryAssistantWidget). They are
# pre-computed after every sync so the first visitor gets an instant, zero-token answer.
WARM_QUESTIONS: tuple[str, ...] = (
    "What pricing plans does MintMyStory offer?",
    "How does the token system work?",
    "What is your refund policy?",
    "Can I download my story as a PDF to print?",
    "Do you use my child’s personal photos?",
    "Do you have a story about a dragon?",
    "Do you have a story about a dragon who bakes cinnamon treats?",
    "Tell me about Maya's Starlight Adventures series.",
    "Are there any stories about outer space?",
)


def normalize_question(question: str) -> str:
    """Normalize repeated/starter questions for exact cache lookup without semantic collisions."""
    collapsed = re.sub(r"\s+", " ", question.strip().lower())
    return collapsed.rstrip("?!.")


class AskResponseCache:
    """Small thread-safe in-memory LRU+TTL cache keyed by index version and normalized question."""

    def __init__(self, max_entries: int = 256, ttl_seconds: int = 3600) -> None:
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._entries: OrderedDict[CacheKey, tuple[float, AskResponse]] = OrderedDict()
        # FastAPI runs sync endpoints in a thread pool, so access must be serialized.
        self._lock = threading.Lock()

    def get(self, key: CacheKey) -> AskResponse | None:
        if self.ttl_seconds <= 0 or self.max_entries <= 0:
            return None
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            expires_at, response = item
            if time.monotonic() >= expires_at:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return response

    def set(self, key: CacheKey, response: AskResponse) -> None:
        if self.ttl_seconds <= 0 or self.max_entries <= 0:
            return
        with self._lock:
            self._entries[key] = (time.monotonic() + self.ttl_seconds, response)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def get_store(settings: Annotated[Settings, Depends(get_settings)]) -> SQLiteIndexStore:
    return SQLiteIndexStore(settings.sqlite_db_path)


def get_embedder(settings: Annotated[Settings, Depends(get_settings)]) -> BaseEmbedder:
    return create_embedder(settings)


def get_reranker(settings: Annotated[Settings, Depends(get_settings)]) -> BaseReranker:
    return create_reranker(settings)


def build_llm_client(settings: Settings) -> BaseLLMClient:
    """Build the primary LLM client, wrapped with fast failover when a secondary is configured.

    When a fallback provider (e.g. Groq) is configured, the primary client fails fast on 429/5xx
    instead of sleeping 10-60s so interactive /ask requests complete well inside gateway timeouts.
    """
    has_explicit_fallback = bool(settings.fallback_llm_api_key)
    has_judge_fallback = bool(
        settings.judge_llm_api_key and settings.llm_provider != settings.judge_llm_provider
    )
    has_fallback = has_explicit_fallback or has_judge_fallback
    primary_backoffs = (0.0,) if has_fallback else (0.0, 1.5)
    primary_timeout = 6.0 if has_fallback else 15.0

    primary = create_llm_client(
        provider=settings.llm_provider,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        timeout=primary_timeout,
        backoffs=primary_backoffs,
    )
    if has_explicit_fallback:
        fallback = create_llm_client(
            provider=settings.fallback_llm_provider,
            model=settings.fallback_llm_model,
            api_key=settings.fallback_llm_api_key,
            base_url=settings.fallback_llm_base_url,
            timeout=10.0,
            backoffs=(0.0, 1.0),
        )
        return FallbackLLMClient(primary, fallback)
    if has_judge_fallback:
        fallback = create_llm_client(
            provider=settings.judge_llm_provider,
            model=settings.judge_llm_model,
            api_key=settings.judge_llm_api_key,
            base_url=settings.judge_llm_base_url,
            timeout=10.0,
            backoffs=(0.0, 1.0),
        )
        return FallbackLLMClient(primary, fallback)
    return primary


def get_llm_client(settings: Annotated[Settings, Depends(get_settings)]) -> BaseLLMClient:
    try:
        return build_llm_client(settings)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


_cache_init_lock = threading.Lock()


def get_ask_cache(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> AskResponseCache:
    """Return the app's response cache, creating it from the injected settings on first use."""
    cache = getattr(request.app.state, "ask_cache", None)
    if cache is None:
        with _cache_init_lock:
            cache = getattr(request.app.state, "ask_cache", None)
            if cache is None:
                cache = AskResponseCache(
                    max_entries=settings.ask_cache_max_entries,
                    ttl_seconds=settings.ask_cache_ttl_seconds,
                )
                request.app.state.ask_cache = cache
    return cache


def _execute_ask_with_trace(
    payload: AskRequest,
    *,
    store: SQLiteIndexStore,
    embedder: BaseEmbedder,
    llm_client: BaseLLMClient,
    settings: Settings,
    cache: AskResponseCache,
    reranker: BaseReranker | None = None,
) -> tuple[AskResponse, QueryLogEntry]:
    """Run /ask with greeting shortcut + cache and construct a structured QueryLogEntry."""
    started = time.perf_counter()
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(UTC).isoformat()
    norm_q = normalize_question(payload.question)

    chitchat = match_conversational_reply(payload.question)
    if chitchat is not None:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        resp = AskResponse(
            question=payload.question,
            answer=chitchat,
            grounded=True,
            citations=[],
            latency_ms=elapsed_ms,
            prompt_tokens=0,
            completion_tokens=0,
            trace_id=trace_id,
        )
        entry = QueryLogEntry(
            trace_id=trace_id,
            created_at=created_at,
            question=payload.question,
            normalized_question=norm_q,
            mode=payload.mode,
            cache_hit=False,
            top_dense_score=None,
            cited_chunk_ids=[],
            grounded=True,
            refusal_reason="chitchat",
            llm_model=None,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=elapsed_ms,
            answer_preview=resp.answer[:240],
        )
        return resp, entry

    key: CacheKey = (
        store.index_version(),
        norm_q,
        payload.mode,
        payload.top_k,
        payload.rerank,
        tuple(sorted(payload.source_types or [])),
    )
    cached = cache.get(key)
    if cached is not None:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        resp = cached.model_copy(
            update={
                "question": payload.question,
                "latency_ms": elapsed_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "trace_id": trace_id,
            }
        )
        entry = QueryLogEntry(
            trace_id=trace_id,
            created_at=created_at,
            question=payload.question,
            normalized_question=norm_q,
            mode=payload.mode,
            cache_hit=True,
            top_dense_score=None,
            cited_chunk_ids=[c.chunk_id for c in resp.citations],
            grounded=resp.grounded,
            refusal_reason=None if resp.grounded else "cached_refusal",
            llm_model="cache",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=elapsed_ms,
            answer_preview=resp.answer[:240],
        )
        return resp, entry

    chunks, embeddings = store.load_chunks_and_embeddings(source_types=payload.source_types)
    scored = retrieve_chunks(
        query=payload.question,
        chunks=chunks,
        mode=payload.mode,
        top_k=payload.top_k,
        rerank=payload.rerank,
        embedder=embedder if payload.mode in ("dense", "hybrid") else None,
        reranker=reranker if payload.rerank else None,
        rrf_k=settings.rrf_k,
        chunk_embeddings=embeddings,
    )
    response, meta = answer_question_with_meta(
        question=payload.question,
        scored_chunks=scored,
        llm_client=llm_client,
        min_dense_score=settings.ask_min_dense_score,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    response = response.model_copy(
        update={
            "trace_id": trace_id,
            "latency_ms": response.latency_ms or elapsed_ms,
        }
    )
    cache.set(key, response)

    top_dense = meta["top_dense_score"]
    entry = QueryLogEntry(
        trace_id=trace_id,
        created_at=created_at,
        question=payload.question,
        normalized_question=norm_q,
        mode=payload.mode,
        cache_hit=False,
        top_dense_score=float(top_dense) if isinstance(top_dense, (int, float)) else None,
        cited_chunk_ids=[c.chunk_id for c in response.citations],
        grounded=response.grounded,
        refusal_reason=str(meta["refusal_reason"]) if meta["refusal_reason"] else None,
        llm_model=str(meta["llm_model"]) if meta["llm_model"] else None,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        latency_ms=response.latency_ms,
        answer_preview=response.answer[:240],
    )
    return response, entry


def answer_with_cache(
    payload: AskRequest,
    *,
    store: SQLiteIndexStore,
    embedder: BaseEmbedder,
    llm_client: BaseLLMClient,
    settings: Settings,
    cache: AskResponseCache,
    reranker: BaseReranker | None = None,
) -> AskResponse:
    """Answer a question; repeats on the same index version need 0 embedding/LLM calls."""
    response, _ = _execute_ask_with_trace(
        payload,
        store=store,
        embedder=embedder,
        llm_client=llm_client,
        settings=settings,
        cache=cache,
        reranker=reranker,
    )
    return response


def warm_ask_cache(
    *,
    store: SQLiteIndexStore,
    embedder: BaseEmbedder,
    settings: Settings,
    cache: AskResponseCache,
    llm_client: BaseLLMClient | None = None,
    questions: Sequence[str] = WARM_QUESTIONS,
) -> int:
    """Best-effort pre-fill of the widget's starter questions; returns how many are cached.

    Uses the same parameters as the NestJS gateway (dense, top_k=5, no rerank) so the cache keys
    match. Questions already cached cost nothing, so an unchanged index re-warms for free. It
    stops at the first provider error instead of hammering a rate-limited API.
    """
    if cache.ttl_seconds <= 0 or cache.max_entries <= 0:
        return 0
    try:
        client = llm_client or build_llm_client(settings)
    except ValueError as exc:
        logger.warning("Skipping cache warm-up: %s", exc)
        return 0

    warmed = 0
    for question in questions:
        try:
            answer_with_cache(
                AskRequest(question=question, top_k=5, mode="dense", rerank=False),
                store=store,
                embedder=embedder,
                llm_client=client,
                settings=settings,
                cache=cache,
            )
            warmed += 1
        except (EmbeddingError, LLMClientError) as exc:
            logger.warning("Cache warm-up stopped after %d question(s): %s", warmed, exc)
            break
    return warmed


def create_app() -> FastAPI:
    app = FastAPI(
        title="MintMyStory Knowledge & Catalog Assistant",
        version="0.1.0",
        description="Hybrid RAG assistant over MintMyStory docs, pricing, public stories & series.",
    )

    @app.get("/health")
    def health(store: Annotated[SQLiteIndexStore, Depends(get_store)]) -> dict[str, object]:
        runs = store.list_sync_runs(limit=1)
        return {
            "status": "ok",
            "index_counts": store.count_by_source_type(),
            "last_sync": runs[0].model_dump() if runs else None,
        }

    @app.get("/demo", response_class=HTMLResponse)
    def demo() -> HTMLResponse:
        return HTMLResponse(content=DEMO_HTML)

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(
        payload: RetrieveRequest,
        store: Annotated[SQLiteIndexStore, Depends(get_store)],
        embedder: Annotated[BaseEmbedder, Depends(get_embedder)],
        reranker: Annotated[BaseReranker, Depends(get_reranker)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> RetrieveResponse:
        chunks, embeddings = store.load_chunks_and_embeddings(source_types=payload.source_types)
        try:
            results = retrieve_chunks(
                query=payload.query,
                chunks=chunks,
                mode=payload.mode,
                top_k=payload.top_k,
                rerank=payload.rerank,
                embedder=embedder if payload.mode in ("dense", "hybrid") else None,
                reranker=reranker if payload.rerank else None,
                rrf_k=settings.rrf_k,
                chunk_embeddings=embeddings,
            )
        except (EmbeddingError, RerankerError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return RetrieveResponse(
            query=payload.query,
            mode=payload.mode,
            rerank=payload.rerank,
            results=results,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(
        payload: AskRequest,
        background_tasks: BackgroundTasks,
        store: Annotated[SQLiteIndexStore, Depends(get_store)],
        embedder: Annotated[BaseEmbedder, Depends(get_embedder)],
        reranker: Annotated[BaseReranker, Depends(get_reranker)],
        llm_client: Annotated[BaseLLMClient, Depends(get_llm_client)],
        settings: Annotated[Settings, Depends(get_settings)],
        cache: Annotated[AskResponseCache, Depends(get_ask_cache)],
    ) -> AskResponse:
        try:
            response, trace_entry = _execute_ask_with_trace(
                payload,
                store=store,
                embedder=embedder,
                llm_client=llm_client,
                settings=settings,
                cache=cache,
                reranker=reranker,
            )
        except (EmbeddingError, RerankerError, LLMClientError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        try:
            store.record_query_log(trace_entry)
        except Exception as exc:  # pragma: no cover - defensive logging guard
            logger.warning("Failed to persist query_log %s: %s", trace_entry.trace_id, exc)

        if settings.langfuse_public_key and settings.langfuse_secret_key:
            background_tasks.add_task(
                emit_langfuse_trace,
                trace_entry,
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
        return response

    @app.get("/admin/analytics", response_model=AnalyticsSummary)
    def admin_analytics(
        store: Annotated[SQLiteIndexStore, Depends(get_store)],
        settings: Annotated[Settings, Depends(get_settings)],
        x_sync_api_key: Annotated[str | None, Header()] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> AnalyticsSummary:
        expected = settings.sync_api_key
        if not expected or not x_sync_api_key or not hmac.compare_digest(x_sync_api_key, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing x-sync-api-key")
        return store.get_analytics_summary(limit=limit)

    @app.post("/admin/sync", response_model=SyncRunStats)
    def admin_sync(
        background_tasks: BackgroundTasks,
        store: Annotated[SQLiteIndexStore, Depends(get_store)],
        embedder: Annotated[BaseEmbedder, Depends(get_embedder)],
        settings: Annotated[Settings, Depends(get_settings)],
        cache: Annotated[AskResponseCache, Depends(get_ask_cache)],
        x_sync_api_key: Annotated[str | None, Header()] = None,
    ) -> SyncRunStats:
        expected = settings.sync_api_key
        if not expected or not x_sync_api_key or not hmac.compare_digest(x_sync_api_key, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing x-sync-api-key")

        try:
            inputs = fetch_public_catalog_chunks(
                database_url=settings.database_url,
                base_url=settings.site_base_url,
            )
            stats = sync_chunks(
                store,
                embedder,
                source_types=["story", "series"],
                incoming_inputs=inputs,
                run_label="weekly_catalog_api",
            )
            # No cache.clear(): any change bumps index_version(), so stale entries can never match.
            # Warm after the response is sent; questions that are still cached cost nothing.
            background_tasks.add_task(
                warm_ask_cache,
                store=store,
                embedder=embedder,
                settings=settings,
                cache=cache,
            )
            return stats
        except (CatalogSyncError, EmbeddingError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
