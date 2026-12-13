from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from mintmystory_rag.api import create_app, get_embedder, get_llm_client, get_reranker, get_store
from mintmystory_rag.config import Settings, get_settings
from mintmystory_rag.embeddings import BaseEmbedder
from mintmystory_rag.llm import BaseLLMClient, LLMResponse
from mintmystory_rag.qa import REFUSAL_ANSWER
from mintmystory_rag.reranker import BaseReranker
from mintmystory_rag.schemas import ChunkInput
from mintmystory_rag.storage import SQLiteIndexStore
from mintmystory_rag.sync import sync_chunks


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
