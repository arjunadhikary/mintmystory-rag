from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest

from mintmystory_rag.embeddings import BaseEmbedder
from mintmystory_rag.schemas import ChunkInput
from mintmystory_rag.site_connector import (
    _polite_get,
    extract_faq_chunks,
    extract_html_page_text,
    extract_pricing_plans_chunks,
    extract_tsx_page_text,
    load_sitemap_site_chunks,
    parse_sitemap_urls,
    rewrite_fetch_origin,
    should_crawl_sitemap_url,
    split_words_with_overlap,
)
from mintmystory_rag.storage import SQLiteIndexStore
from mintmystory_rag.sync import sync_chunks


class CountingEmbedder(BaseEmbedder):
    """Counts how many texts are actually embedded to verify incremental diffing."""

    def __init__(self) -> None:
        self.embedded_count = 0

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.embedded_count += len(texts)
        rows = [[float(len(t)), 1.0] for t in texts]
        arr = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / norms


def test_incremental_sync_skips_unchanged_and_prunes_deleted(tmp_path: Path) -> None:
    store = SQLiteIndexStore(tmp_path / "sync.db")
    embedder = CountingEmbedder()

    batch_1 = [
        ChunkInput(
            doc_id="story_1",
            source_type="story",
            title="Ignis the Dragon",
            url="https://mintmystory.com/story/1",
            text="A dragon who bakes cinnamon crusts.",
        ),
        ChunkInput(
            doc_id="story_2",
            source_type="story",
            title="Luna's Moon Trip",
            url="https://mintmystory.com/story/2",
            text="Luna flies a silver rocket to the moon.",
        ),
    ]

    stats1 = sync_chunks(
        store,
        embedder,
        source_types=["story"],
        incoming_inputs=batch_1,
        run_label="weekly_catalog",
    )
    assert stats1.chunks_added == 2
    assert stats1.chunks_updated == 0
    assert stats1.chunks_unchanged == 0
    assert stats1.chunks_deleted == 0
    assert embedder.embedded_count == 2

    # Second run: story_1 unchanged, story_2 updated, story_3 added
    batch_2 = [
        batch_1[0],
        ChunkInput(
            doc_id="story_2",
            source_type="story",
            title="Luna's Moon Trip",
            url="https://mintmystory.com/story/2",
            text="Luna flies a golden rocket to Mars.",
        ),
        ChunkInput(
            doc_id="story_3",
            source_type="story",
            title="Pip's Rainy Walk",
            url="https://mintmystory.com/story/3",
            text="A brown puppy splashes in puddles.",
        ),
    ]
    stats2 = sync_chunks(
        store,
        embedder,
        source_types=["story"],
        incoming_inputs=batch_2,
        run_label="weekly_catalog",
    )
    assert stats2.chunks_added == 1
    assert stats2.chunks_updated == 1
    assert stats2.chunks_unchanged == 1
    assert stats2.chunks_deleted == 0
    # Only 2 new/updated chunks embedded (not 3!)
    assert embedder.embedded_count == 4

    # Third run: story_3 unpublished -> deleted cleanly without embedding anything
    stats3 = sync_chunks(
        store,
        embedder,
        source_types=["story"],
        incoming_inputs=batch_2[:2],
        run_label="weekly_catalog",
    )
    assert stats3.chunks_deleted == 1
    assert stats3.chunks_unchanged == 2
    assert embedder.embedded_count == 4
    assert store.count_by_source_type() == {"story": 2}
    assert len(store.list_sync_runs()) == 3


def test_site_parsers_extract_faq_pricing_and_tsx(tmp_path: Path) -> None:
    faq_file = tmp_path / "faq.ts"
    faq_file.write_text(
        'export const faqData = [{ question: "Can I print?", answer: "Yes, download PDF." }];',
        encoding="utf-8",
    )
    faq_chunks = extract_faq_chunks(faq_file, "https://mintmystory.com")
    assert len(faq_chunks) == 1
    assert "Can I print?" in faq_chunks[0].text
    assert faq_chunks[0].url == "https://mintmystory.com/faq"

    plans_file = tmp_path / "subscription-plans.ts"
    plans_file.write_text(
        """
        export const SUBSCRIPTION_PLANS = [
          {
            id: 'pro',
            name: 'Author Pro',
            price: 19.99,
            tokens: 500,
            description: 'For frequent storytellers',
            features: ['PDF Export', 'Priority images'],
          },
        ];
        """,
        encoding="utf-8",
    )
    plan_chunks = extract_pricing_plans_chunks(plans_file, "https://mintmystory.com")
    assert len(plan_chunks) == 2
    assert any("Author Pro" in c.text and "$19.99" in c.text for c in plan_chunks)

    tsx = """
    export const metadata = { title: { absolute: 'Features | MintMyStory' } };
    export default function Page() {
      return (<div><h1>Create Magical Books</h1><p>With consistent illustrations.</p></div>);
    }
    """
    title, body = extract_tsx_page_text(tsx)
    assert title == "Features | MintMyStory"
    assert "Create Magical Books" in body
    assert len(split_words_with_overlap("word " * 400, chunk_words=200, overlap_words=30)) == 3


def test_sitemap_parser_and_html_extractor() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://mintmystory.com/pricing</loc></url>
      <url><loc>https://mintmystory.com/story/abc-123</loc></url>
      <url><loc>https://mintmystory.com/series/mayas-adventures</loc></url>
      <url><loc>https://mintmystory.com/blog/bedtime-tips</loc></url>
    </urlset>
    """
    urls = parse_sitemap_urls(xml)
    assert len(urls) == 4
    kept = [u for u in urls if should_crawl_sitemap_url(u)]
    assert kept == [
        "https://mintmystory.com/pricing",
        "https://mintmystory.com/blog/bedtime-tips",
    ]

    html_doc = """
    <html>
      <head><title>Pricing | MintMyStory</title><style>.x{color:red}</style></head>
      <body>
        <nav>Home Login Sign Up</nav>
        <main>
          <h1>Pay-As-You-Go Token Packs</h1>
          <p>Starter Pack costs $0.96 for 200 tokens.</p>
        </main>
        <footer>Copyright 2026 MintMyStory</footer>
      </body>
    </html>
    """
    title, body = extract_html_page_text(html_doc)
    assert title == "Pricing | MintMyStory"
    assert "Starter Pack costs $0.96 for 200 tokens." in body
    assert "Home Login Sign Up" not in body
    assert "Copyright 2026" not in body


def test_polite_get_honours_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, request=request)
        return httpx.Response(200, text="ok", request=request)

    sleeps: list[float] = []
    monkeypatch.setattr("mintmystory_rag.site_connector.time.sleep", sleeps.append)
    client = httpx.Client(transport=httpx.MockTransport(handler))

    resp = _polite_get(client, "https://example.com/sitemap.xml")

    assert resp.status_code == 200
    assert calls["n"] == 2
    assert sleeps == [3.0]


def test_polite_get_gives_up_instead_of_hammering(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, request=request)

    monkeypatch.setattr("mintmystory_rag.site_connector.time.sleep", lambda _s: None)
    client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(httpx.HTTPStatusError):
        _polite_get(client, "https://example.com/sitemap.xml", max_retries=2)

    assert calls["n"] == 3


def test_sitemap_origin_override_and_at_prefix_filtering() -> None:
    assert not should_crawl_sitemap_url("https://mintmystory.com/@arjun-adhikari/some-story-123")
    assert not should_crawl_sitemap_url("https://mintmystory.com/@arjun-adhikari")
    assert not should_crawl_sitemap_url("https://mintmystory.com/stories/fantasy")
    assert not should_crawl_sitemap_url("https://mintmystory.com/create/custom")
    assert should_crawl_sitemap_url("https://mintmystory.com/pricing")
    assert should_crawl_sitemap_url("https://mintmystory.com/blog/engineering-ai-safety")

    assert (
        rewrite_fetch_origin("https://mintmystory.com/pricing", "http://localhost:3000")
        == "http://localhost:3000/pricing"
    )

    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://mintmystory.com/pricing</loc></url>
      <url><loc>https://mintmystory.com/@arjun-adhikari/some-story</loc></url>
    </urlset>
    """
    fetched_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        fetched_urls.append(str(request.url))
        if request.url.path == "/sitemap.xml":
            return httpx.Response(200, text=xml, request=request)
        if request.url.path == "/pricing":
            html_page = (
                "<html><head><title>Pricing | MintMyStory</title></head>"
                "<body><main><h1>Pricing Plans</h1>"
                "<p>Starter Pack includes 200 tokens for $0.96 with full illustrations.</p>"
                "</main></body></html>"
            )
            return httpx.Response(200, text=html_page, request=request)
        return httpx.Response(404, request=request)

    chunks = load_sitemap_site_chunks(
        "http://localhost:3000/sitemap.xml",
        delay_s=0.0,
        origin_override="http://localhost:3000",
        transport=httpx.MockTransport(handler),
    )

    assert fetched_urls == [
        "http://localhost:3000/sitemap.xml",
        "http://localhost:3000/pricing",
    ]
    assert len(chunks) == 1
    assert chunks[0].url == "https://mintmystory.com/pricing"
    assert "Starter Pack includes 200 tokens" in chunks[0].text
