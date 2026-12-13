from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

from mintmystory_rag.catalog_connector import CatalogSyncError, fetch_public_catalog_chunks
from mintmystory_rag.config import Settings, get_settings
from mintmystory_rag.embeddings import BaseEmbedder, EmbeddingError, create_embedder
from mintmystory_rag.llm import BaseLLMClient, LLMClientError, create_llm_client
from mintmystory_rag.qa import answer_question
from mintmystory_rag.reranker import BaseReranker, RerankerError, create_reranker
from mintmystory_rag.retrieval import retrieve_chunks
from mintmystory_rag.schemas import (
    AskRequest,
    AskResponse,
    RetrieveRequest,
    RetrieveResponse,
    SyncRunStats,
)
from mintmystory_rag.storage import SQLiteIndexStore
from mintmystory_rag.sync import sync_chunks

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


def get_store(settings: Annotated[Settings, Depends(get_settings)]) -> SQLiteIndexStore:
    return SQLiteIndexStore(settings.sqlite_db_path)


def get_embedder(settings: Annotated[Settings, Depends(get_settings)]) -> BaseEmbedder:
    return create_embedder(settings)


def get_reranker(settings: Annotated[Settings, Depends(get_settings)]) -> BaseReranker:
    return create_reranker(settings)


def get_llm_client(settings: Annotated[Settings, Depends(get_settings)]) -> BaseLLMClient:
    try:
        return create_llm_client(
            provider=settings.llm_provider,
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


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
        store: Annotated[SQLiteIndexStore, Depends(get_store)],
        embedder: Annotated[BaseEmbedder, Depends(get_embedder)],
        reranker: Annotated[BaseReranker, Depends(get_reranker)],
        llm_client: Annotated[BaseLLMClient, Depends(get_llm_client)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> AskResponse:
        chunks, embeddings = store.load_chunks_and_embeddings(source_types=payload.source_types)
        try:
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
            return answer_question(
                question=payload.question,
                scored_chunks=scored,
                llm_client=llm_client,
                min_dense_score=settings.ask_min_dense_score,
            )
        except (EmbeddingError, RerankerError, LLMClientError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/admin/sync", response_model=SyncRunStats)
    def admin_sync(
        store: Annotated[SQLiteIndexStore, Depends(get_store)],
        embedder: Annotated[BaseEmbedder, Depends(get_embedder)],
        settings: Annotated[Settings, Depends(get_settings)],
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
            return sync_chunks(
                store,
                embedder,
                source_types=["story", "series"],
                incoming_inputs=inputs,
                run_label="weekly_catalog_api",
            )
        except (CatalogSyncError, EmbeddingError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
