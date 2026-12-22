from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

from mintmystory_rag.api import (
    AskResponseCache,
    create_app,
    get_embedder,
    get_llm_client,
    get_reranker,
    get_store,
    warm_ask_cache,
)
from mintmystory_rag.config import Settings, get_settings
from mintmystory_rag.embeddings import BaseEmbedder
from mintmystory_rag.llm import (
    BaseLLMClient,
    FallbackLLMClient,
    LLMClientError,
    LLMResponse,
)
from mintmystory_rag.qa import REFUSAL_ANSWER
from mintmystory_rag.reranker import BaseReranker
from mintmystory_rag.schemas import ChunkInput, QueryLogEntry
from mintmystory_rag.storage import SQLiteIndexStore
from mintmystory_rag.sync import sync_chunks
from mintmystory_rag.tracing import emit_langfuse_trace


class TinyEmbedder(BaseEmbedder):
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            t = text.lower()
            vec = [
                1.0 if any(w in t for w in ("price", "pricing", "plan", "cost", "pro")) else 0.0,
                1.0 if any(w in t for w in ("dragon", "ignis", "cinnamon")) else 0.0,
            ]
            norm = float(np.linalg.norm(vec))
            rows.append([v / norm for v in vec] if norm > 0.0 else vec)
        return np.asarray(rows, dtype=np.float32)


class TinyReranker(BaseReranker):
    def score(self, query: str, documents: list[str]) -> list[float]:
        return [1.0 for _ in documents]


class StubQALLM(BaseLLMClient):
    def __init__(self, target_chunk_id: str) -> None:
        self.target_chunk_id = target_chunk_id
        self.calls = 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> LLMResponse:
        self.calls += 1
        payload = {
            "grounded": True,
            "answer": "Yes, MintMyStory has 'Ignis and the Mountain of Golden Cinnamon Crusts'.",
            "cited_chunk_ids": [self.target_chunk_id],
        }
        return LLMResponse(
            text=json.dumps(payload),
            model="stub",
            prompt_tokens=80,
            completion_tokens=20,
            latency_ms=42.0,
        )


def test_retrieve_ask_refusal_demo_and_admin_auth(tmp_path: Path) -> None:
    store = SQLiteIndexStore(tmp_path / "api.db")
    embedder = TinyEmbedder()
    inputs = [
        ChunkInput(
            doc_id="story_ignis",
            source_type="story",
            title="Ignis and the Mountain of Golden Cinnamon Crusts",
            url="https://mintmystory.com/story/ignis",
            section="story_catalog",
            text="A story about Ignis the dragon who bakes golden cinnamon crusts.",
        ),
        ChunkInput(
            doc_id="pricing",
            source_type="site_page",
            title="MintMyStory Pricing",
            url="https://mintmystory.com/pricing",
            section="Pro Plan",
            text="Pro plan costs $19.99 per month.",
        ),
    ]
    sync_chunks(
        store,
        embedder,
        source_types=["story", "site_page"],
        incoming_inputs=inputs,
        run_label="test",
    )
    chunks, _ = store.load_chunks_and_embeddings()
    ignis_chunk = [c for c in chunks if c.doc_id == "story_ignis"][0]

    llm = StubQALLM(target_chunk_id=ignis_chunk.chunk_id)
    test_settings = Settings(
        sqlite_db_path=tmp_path / "api.db",
        sync_api_key="super-secret-key",
        ask_min_dense_score=0.35,
    )
    app = create_app()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_reranker] = lambda: TinyReranker()
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_settings] = lambda: test_settings

    client = TestClient(app)

    # 1. Health & demo UI
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["index_counts"] == {"site_page": 1, "story": 1}

    demo = client.get("/demo")
    assert demo.status_code == 200
    assert "MintMyStory Knowledge" in demo.text

    # 2. Retrieve with source_types filter
    ret = client.post(
        "/retrieve",
        json={"query": "dragon cinnamon", "top_k": 2, "mode": "hybrid", "source_types": ["story"]},
    )
    assert ret.status_code == 200
    assert len(ret.json()["results"]) == 1
    assert ret.json()["results"][0]["chunk"]["doc_id"] == "story_ignis"

    # 3. Grounded /ask with verified citation
    ask_ok = client.post("/ask", json={"question": "Is there a story about a dragon?"})
    assert ask_ok.status_code == 200
    body = ask_ok.json()
    assert body["grounded"] is True
    assert len(body["citations"]) == 1
    assert body["citations"][0]["url"] == "https://mintmystory.com/story/ignis"
    assert llm.calls == 1

    # 4. Out-of-scope /ask refused at Gate 1 (dense_score=0.0 < 0.35, zero LLM calls!)
    ask_oos = client.post("/ask", json={"question": "What is the weather on Mars today?"})
    assert ask_oos.status_code == 200
    oos = ask_oos.json()
    assert oos["grounded"] is False
    assert oos["answer"] == REFUSAL_ANSWER
    assert oos["citations"] == []
    assert llm.calls == 1  # Gate 1 refused before calling LLM!

    # 5. Admin sync rejects missing/wrong API key
    unauth = client.post("/admin/sync", headers={"x-sync-api-key": "wrong"})
    assert unauth.status_code == 401


class FailingLLM(BaseLLMClient):
    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> LLMResponse:
        self.calls += 1
        raise LLMClientError("Primary rate limit 429")


class CountingEmbedder(TinyEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return super().embed_texts(texts)


def test_fallback_llm_client_fails_over_on_error() -> None:
    primary = FailingLLM()
    secondary = StubQALLM(target_chunk_id="chk_123")
    client = FallbackLLMClient(primary=primary, fallback=secondary)

    resp = client.complete("sys", "user", json_mode=True)

    assert primary.calls == 1
    assert secondary.calls == 1
    assert resp.model == "stub"


def test_ask_response_cache_normalizes_and_invalidates_on_index_change(tmp_path: Path) -> None:
    store = SQLiteIndexStore(tmp_path / "cache.db")
    embedder = CountingEmbedder()
    base_inputs = [
        ChunkInput(
            doc_id="pricing",
            source_type="site_page",
            title="MintMyStory Pricing",
            url="https://mintmystory.com/pricing",
            section="Plans",
            text="Pro plan costs $19.99 per month.",
        ),
    ]
    sync_chunks(
        store,
        embedder,
        source_types=["site_page"],
        incoming_inputs=base_inputs,
        run_label="init",
    )
    chunks, _ = store.load_chunks_and_embeddings()
    llm = StubQALLM(target_chunk_id=chunks[0].chunk_id)
    embedder.calls = 0

    test_settings = Settings(
        sqlite_db_path=tmp_path / "cache.db",
        ask_min_dense_score=0.35,
        ask_cache_ttl_seconds=3600,
    )
    app = create_app()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_reranker] = lambda: TinyReranker()
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_settings] = lambda: test_settings

    client = TestClient(app)

    r1 = client.post("/ask", json={"question": "What pricing plans does MintMyStory offer?"})
    assert r1.status_code == 200
    assert llm.calls == 1
    assert embedder.calls == 1
    assert r1.json()["prompt_tokens"] == 80

    # Normalized repeat hits cache: zero extra embedder or LLM calls
    r2 = client.post("/ask", json={"question": "  what pricing plans does mintmystory offer  "})
    assert r2.status_code == 200
    assert llm.calls == 1
    assert embedder.calls == 1
    assert r2.json()["prompt_tokens"] == 0
    assert r2.json()["completion_tokens"] == 0
    assert r2.json()["question"] == "what pricing plans does mintmystory offer"

    # Updating the index bumps index_version() and invalidates cached responses
    updated_inputs = [
        *base_inputs,
        ChunkInput(
            doc_id="starter",
            source_type="site_page",
            title="Starter Pack",
            url="https://mintmystory.com/pricing",
            section="Starter",
            text="Starter pack costs $0.96 one time.",
        ),
    ]
    sync_chunks(
        store,
        embedder,
        source_types=["site_page"],
        incoming_inputs=updated_inputs,
        run_label="update",
    )
    embedder.calls = 0

    r3 = client.post("/ask", json={"question": "What pricing plans does MintMyStory offer?"})
    assert r3.status_code == 200
    assert llm.calls == 2
    assert embedder.calls == 1
    assert r3.json()["prompt_tokens"] == 80


def _pricing_store(tmp_path: Path, embedder: BaseEmbedder) -> SQLiteIndexStore:
    store = SQLiteIndexStore(tmp_path / "warm.db")
    sync_chunks(
        store,
        embedder,
        source_types=["site_page"],
        incoming_inputs=[
            ChunkInput(
                doc_id="pricing",
                source_type="site_page",
                title="MintMyStory Pricing",
                url="https://mintmystory.com/pricing",
                section="Plans",
                text="Pro plan costs $19.99 per month.",
            )
        ],
        run_label="init",
    )
    return store


def test_warm_ask_cache_prefills_so_the_first_visitor_hits_the_cache(tmp_path: Path) -> None:
    embedder = CountingEmbedder()
    store = _pricing_store(tmp_path, embedder)
    chunks, _ = store.load_chunks_and_embeddings()
    llm = StubQALLM(target_chunk_id=chunks[0].chunk_id)
    settings = Settings(sqlite_db_path=tmp_path / "warm.db", ask_min_dense_score=0.35)
    cache = AskResponseCache(max_entries=16, ttl_seconds=3600)
    question = "What pricing plans does MintMyStory offer?"

    warmed = warm_ask_cache(
        store=store,
        embedder=embedder,
        settings=settings,
        cache=cache,
        llm_client=llm,
        questions=(question,),
    )
    assert warmed == 1
    assert llm.calls == 1

    # Same cache attached to the app: the widget's request (dense, top_k=5, no rerank) is a hit.
    app = create_app()
    app.state.ask_cache = cache
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_reranker] = lambda: TinyReranker()
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)

    embedder.calls = 0
    resp = client.post(
        "/ask",
        json={"question": question, "top_k": 5, "mode": "dense", "rerank": False},
    )
    assert resp.status_code == 200
    assert resp.json()["prompt_tokens"] == 0
    assert llm.calls == 1
    assert embedder.calls == 0

    # Warming again is free: everything is already cached.
    warm_ask_cache(
        store=store,
        embedder=embedder,
        settings=settings,
        cache=cache,
        llm_client=llm,
        questions=(question,),
    )
    assert llm.calls == 1


def test_warm_ask_cache_stops_at_first_provider_error(tmp_path: Path) -> None:
    embedder = CountingEmbedder()
    store = _pricing_store(tmp_path, embedder)
    failing = FailingLLM()
    settings = Settings(sqlite_db_path=tmp_path / "warm.db", ask_min_dense_score=0.35)
    cache = AskResponseCache(max_entries=16, ttl_seconds=3600)

    warmed = warm_ask_cache(
        store=store,
        embedder=embedder,
        settings=settings,
        cache=cache,
        llm_client=failing,
        questions=(
            "What pricing plans does MintMyStory offer?",
            "What is the pro plan price?",
        ),
    )

    assert warmed == 0
    assert failing.calls == 1  # did not keep hammering the failing provider


def test_greetings_and_thanks_bypass_gate1_with_zero_tokens(tmp_path: Path) -> None:
    embedder = CountingEmbedder()
    store = _pricing_store(tmp_path, embedder)
    chunks, _ = store.load_chunks_and_embeddings()
    llm = StubQALLM(target_chunk_id=chunks[0].chunk_id)
    embedder.calls = 0

    settings = Settings(sqlite_db_path=tmp_path / "warm.db", ask_min_dense_score=0.55)
    app = create_app()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_reranker] = lambda: TinyReranker()
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)

    for greeting in ("Hi", "Hello!", "Bonjour", "Hallo!", "Thanks!", "Merci"):
        resp = client.post("/ask", json={"question": greeting, "mode": "dense"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["grounded"] is True
        assert body["citations"] == []
        assert body["prompt_tokens"] == 0
        assert body["completion_tokens"] == 0
        assert body["answer"] != REFUSAL_ANSWER

    assert embedder.calls == 0
    assert llm.calls == 0

    # Real out-of-scope factual question is still refused at Gate 1
    oos = client.post("/ask", json={"question": "What is the weather on Mars?", "mode": "dense"})
    assert oos.status_code == 200
    assert oos.json()["grounded"] is False
    assert oos.json()["answer"] == REFUSAL_ANSWER


def test_admin_analytics_endpoint_and_langfuse_tracer(tmp_path: Path) -> None:
    embedder = CountingEmbedder()
    store = _pricing_store(tmp_path, embedder)
    chunks, _ = store.load_chunks_and_embeddings()
    llm = StubQALLM(target_chunk_id=chunks[0].chunk_id)
    settings = Settings(
        sqlite_db_path=tmp_path / "warm.db",
        sync_api_key="analytics-secret",
        ask_min_dense_score=0.35,
    )
    app = create_app()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_reranker] = lambda: TinyReranker()
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app)

    # Unauthorized request is rejected
    assert client.get("/admin/analytics").status_code == 401

    # Generate 1 grounded, 1 cache hit, and 1 out-of-scope refusal
    r1 = client.post("/ask", json={"question": "What pricing plans exist?", "mode": "dense"})
    r2 = client.post("/ask", json={"question": "what pricing plans exist", "mode": "dense"})
    r3 = client.post("/ask", json={"question": "Weather on Mars?", "mode": "dense"})
    assert r1.json()["trace_id"].startswith("tr_")
    assert r2.json()["trace_id"] != r1.json()["trace_id"]
    assert r3.json()["grounded"] is False

    res = client.get("/admin/analytics", headers={"x-sync-api-key": "analytics-secret"})
    assert res.status_code == 200
    data = res.json()
    assert data["total_queries"] == 3
    assert data["grounded_count"] == 2
    assert data["refusal_count"] == 1
    assert data["cache_hit_count"] == 1
    assert data["recent_refusals"][0]["question"] == "Weather on Mars?"

    # Langfuse tracer: no-op when unconfigured, posts ingestion batch when configured
    sample_entry = QueryLogEntry(
        trace_id="tr_test123",
        created_at="2026-12-22T00:00:00+00:00",
        question="What pricing plans exist?",
        normalized_question="what pricing plans exist",
        mode="dense",
        cache_hit=False,
        top_dense_score=0.82,
        cited_chunk_ids=["chk_1"],
        grounded=True,
        llm_model="gemini-3.5-flash-lite",
        prompt_tokens=100,
        completion_tokens=20,
        latency_ms=150.0,
        answer_preview="Starter Pack is $0.96.",
    )
    assert emit_langfuse_trace(sample_entry, public_key="", secret_key="") is False

    captured: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/public/otel/v1/traces"
        assert request.headers["authorization"].startswith("Basic ")
        assert request.headers["x-langfuse-ingestion-version"] == "4"
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={"partialSuccess": {}}, request=request)

    ok = emit_langfuse_trace(
        sample_entry,
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        host="https://cloud.langfuse.com",
        transport=httpx.MockTransport(handler),
    )
    assert ok is True
    assert len(captured) == 1
    resource_spans = captured[0]["resourceSpans"]
    assert isinstance(resource_spans, list)
    assert len(resource_spans) == 1


def test_duplicate_url_citations_are_deduplicated() -> None:
    from mintmystory_rag.qa import answer_question
    from mintmystory_rag.schemas import ScoredChunk

    c1 = ChunkInput(
        doc_id="site_about",
        source_type="site_page",
        chunk_index=0,
        title="About MintMyStory",
        url="https://mintmystory.com/about",
        section="/about (part 1)",
        text="MintMyStory was founded by Arjun Adhikari.",
    ).to_chunk("2026-12-22T00:00:00Z")
    c2 = ChunkInput(
        doc_id="site_about",
        source_type="site_page",
        chunk_index=1,
        title="About MintMyStory",
        url="https://mintmystory.com/about",
        section="/about (part 2)",
        text="Created by parents, educators, and technologists.",
    ).to_chunk("2026-12-22T00:00:00Z")

    class MultiCiteLLM(BaseLLMClient):
        def complete(
            self,
            system_prompt: str,
            user_prompt: str,
            *,
            temperature: float = 0.0,
            json_mode: bool = False,
            seed: int | None = None,
        ) -> LLMResponse:
            return LLMResponse(
                text=json.dumps(
                    {
                        "grounded": True,
                        "answer": "MintMyStory was founded by Arjun Adhikari.",
                        "cited_chunk_ids": [c1.chunk_id, c2.chunk_id],
                    }
                ),
                model="stub",
            )

    scored = [
        ScoredChunk(chunk=c1, score=0.9, dense_score=0.9),
        ScoredChunk(chunk=c2, score=0.85, dense_score=0.85),
    ]
    ans = answer_question("Who is the team?", scored, MultiCiteLLM(), min_dense_score=0.5)
    assert ans.grounded is True
    assert len(ans.citations) == 1
    assert ans.citations[0].url == "https://mintmystory.com/about"
