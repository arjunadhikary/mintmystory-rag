from __future__ import annotations

import html
import logging
import re
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

import httpx

from mintmystory_rag.schemas import ChunkInput

logger = logging.getLogger(__name__)

# Routes handled by Postgres catalog_connector.py or interactive app flows
# (skip during sitemap HTML crawl so we only index product/docs/blog pages)
SITEMAP_SKIP_PREFIXES: tuple[str, ...] = (
    "/@",
    "/story/",
    "/stories",
    "/story-directory",
    "/series/",
    "/explore",
    "/create",
    "/profile/",
    "/api/",
    "/admin",
    "/login",
    "/verify-otp",
    "/checkout",
    "/dashboard",
    "/settings",
)

PUBLIC_PAGE_ROUTES: tuple[str, ...] = (
    "pricing",
    "features",
    "faq",
    "how-it-works",
    "safety",
    "editorial-policy",
    "refund",
    "privacy",
    "terms",
    "about",
    "for-teachers",
    "adhd-friendly-stories",
    "character-anchoring",
    "personalized-storybook-child-face",
    "vs/canva",
    "vs/childbook-ai",
    "vs/gemini-storybook",
    "vs/lovetoread",
    "vs/storyjumper",
    "vs/toonystory",
    "vs/wonderbly",
)


def split_words_with_overlap(
    text: str,
    *,
    chunk_words: int = 260,
    overlap_words: int = 40,
) -> list[str]:
    """Split text into overlapping word windows for clean retrieval granularity."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(1, chunk_words - overlap_words)
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if len(window) < 25 and chunks:
            chunks[-1] = f"{chunks[-1]} {' '.join(window)}"
            break
        chunks.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return chunks


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def extract_tsx_page_text(source: str) -> tuple[str | None, str]:
    """Extract readable title, metadata description, and visible JSX text from a Next.js page."""
    # Try to capture metadata title
    title_match = re.search(
        r"absolute\s*:\s*['\"]([^'\"]{3,140})['\"]|title\s*:\s*['\"]([^'\"]{3,140})['\"]",
        source,
    )
    title = (title_match.group(1) or title_match.group(2)) if title_match else None

    parts: list[str] = []
    desc_match = re.search(r"description\s*:\s*['\"]([^'\"]{15,400})['\"]", source)
    if desc_match:
        parts.append(desc_match.group(1).strip())

    # Slice from `return (` onward to focus on rendered JSX content
    ret_idx = source.find("return (")
    jsx = source[ret_idx:] if ret_idx != -1 else source

    # Strip JSX comments, script/svg/style blocks, and tag markup
    jsx = re.sub(r"\{\s*/\*.*?\*/\s*\}", " ", jsx, flags=re.DOTALL)
    jsx = re.sub(r"<(script|svg|style)\b[^>]*>.*?</\1>", " ", jsx, flags=re.DOTALL | re.IGNORECASE)
    # Extract visible text between > ... < (including multi-line JSX <p> blocks)
    text_segments = re.findall(r">([^<>{}]+)<", jsx)
    for seg in text_segments:
        cleaned = _clean_whitespace(seg)
        if len(cleaned) >= 4 and not cleaned.startswith(("className", "http", "import ")):
            parts.append(cleaned)

    # Deduplicate consecutive identical lines
    deduped: list[str] = []
    for part in parts:
        if not deduped or deduped[-1] != part:
            deduped.append(part)

    return title, " ".join(deduped)


def extract_faq_chunks(faq_path: Path, base_url: str) -> list[ChunkInput]:
    """Extract structured Q&A pairs from apps/web/src/data/faq.ts."""
    if not faq_path.exists():
        return []
    raw = faq_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r'question\s*:\s*"([^"]+)"\s*,\s*answer\s*:\s*"([^"]+)"',
        flags=re.DOTALL,
    )
    chunks: list[ChunkInput] = []
    for idx, match in enumerate(pattern.finditer(raw)):
        q = _clean_whitespace(match.group(1))
        a = _clean_whitespace(match.group(2))
        chunks.append(
            ChunkInput(
                doc_id="site_faq",
                source_type="site_page",
                chunk_index=idx,
                title="MintMyStory FAQ",
                url=f"{base_url.rstrip('/')}/faq",
                section=q,
                text=f"Q: {q}\nA: {a}",
                metadata={"route": "/faq"},
            )
        )
    return chunks


def extract_pricing_plans_chunks(plans_path: Path, base_url: str) -> list[ChunkInput]:
    """Extract subscription/token packs, exact prices, free tokens, and features from TS config."""
    if not plans_path.exists():
        return []
    raw = plans_path.read_text(encoding="utf-8")
    arr_match = re.search(
        r"(?:SUBSCRIPTION_PLANS|TOKEN_PACKS)[^=]*=\s*\[(.*?)\];",
        raw,
        flags=re.DOTALL,
    )
    body = arr_match.group(1) if arr_match else raw
    free_tok_m = re.search(r"INITIAL_FREE_TOKENS\s*=\s*([0-9]+)", raw)

    chunks: list[ChunkInput] = []
    overview_lines: list[str] = []
    if free_tok_m:
        overview_lines.append(
            f"Free tier: starts with {free_tok_m.group(1)} free tokens (no credit card required)."
        )

    plan_blocks = re.split(r"\n\s*\{\s*\n(?=\s*id\s*:)", body)
    for idx, block in enumerate(plan_blocks):
        name_m = re.search(r"name\s*:\s*['\"]([^'\"]+)['\"]", block)
        if not name_m:
            continue
        name = name_m.group(1).strip()
        price_m = re.search(r"price\s*:\s*['\"]?(\$?[0-9]+(?:\.[0-9]+)?)['\"]?", block)
        orig_m = re.search(r"originalPrice\s*:\s*['\"]?(\$?[0-9]+(?:\.[0-9]+)?)['\"]?", block)
        tokens_m = re.search(r"tokens\s*:\s*([0-9]+)", block)
        period_m = re.search(r"(?:billingPeriod|interval|period)\s*:\s*['\"]([^'\"]+)['\"]", block)
        tagline_m = re.search(r"(?:tagline|description)\s*:\s*['\"]([^'\"]+)['\"]", block)
        features_m = re.search(r"features\s*:\s*\[(.*?)\]", block, flags=re.DOTALL)
        features: list[str] = []
        if features_m:
            features = re.findall(r"['\"]([^'\"]{3,160})['\"]", features_m.group(1))

        lines = [f"Plan: {name}."]
        price_str = ""
        if price_m:
            raw_price = price_m.group(1)
            price_str = raw_price if raw_price.startswith("$") else f"${raw_price}"
            period = f" / {period_m.group(1)}" if period_m else " (one-time token pack)"
            orig_note = f" (regularly {orig_m.group(1)})" if orig_m else ""
            lines.append(f"Price: {price_str}{period}{orig_note}.")
        if tokens_m:
            lines.append(f"Tokens included: {tokens_m.group(1)}.")
        if tagline_m:
            lines.append(f"{tagline_m.group(1).strip()}.")
        if features:
            lines.append("Features: " + "; ".join(features) + ".")

        summary_bits = [name]
        if price_str:
            summary_bits.append(price_str)
        if tokens_m:
            summary_bits.append(f"{tokens_m.group(1)} tokens")
        if features:
            summary_bits.append(features[1] if len(features) > 1 else features[0])
        overview_lines.append(" - ".join(summary_bits) + ".")

        chunks.append(
            ChunkInput(
                doc_id="site_pricing_plans",
                source_type="site_page",
                chunk_index=idx + 1,
                title=f"MintMyStory Pricing — {name}",
                url=f"{base_url.rstrip('/')}/pricing",
                section=name,
                text=" ".join(lines),
                metadata={"route": "/pricing", "plan_name": name},
            )
        )

    if overview_lines:
        chunks.insert(
            0,
            ChunkInput(
                doc_id="site_pricing_plans",
                source_type="site_page",
                chunk_index=0,
                title="MintMyStory Pricing & Token Packs Overview",
                url=f"{base_url.rstrip('/')}/pricing",
                section="All Pricing Plans",
                text="MintMyStory pay-as-you-go pricing plans: " + " ".join(overview_lines),
                metadata={"route": "/pricing"},
            ),
        )
    return chunks


def load_mintmystory_site_chunks(
    web_src_dir: Path,
    base_url: str = "https://mintmystory.com",
) -> list[ChunkInput]:
    """Load all public MintMyStory docs, pricing plans, FAQ, and comparison pages as chunks."""
    chunks: list[ChunkInput] = []
    app_dir = web_src_dir / "app"

    # 1. Structured pricing plans & FAQ data files
    chunks.extend(
        extract_pricing_plans_chunks(web_src_dir / "config" / "subscription-plans.ts", base_url)
    )
    chunks.extend(extract_faq_chunks(web_src_dir / "data" / "faq.ts", base_url))

    # 2. Public Next.js App Router pages
    for route in PUBLIC_PAGE_ROUTES:
        page_file = app_dir / route / "page.tsx"
        if not page_file.exists():
            continue
        raw = page_file.read_text(encoding="utf-8")
        title, body = extract_tsx_page_text(raw)
        if len(body) < 40:
            continue
        resolved_title = title or f"MintMyStory — {route.replace('-', ' ').title()}"
        url = f"{base_url.rstrip('/')}/{route}"
        doc_id = f"site_{route.replace('/', '_')}"

        for idx, window in enumerate(split_words_with_overlap(body)):
            chunks.append(
                ChunkInput(
                    doc_id=doc_id,
                    source_type="site_page",
                    chunk_index=idx,
                    title=resolved_title,
                    url=url,
                    section=f"/{route} (part {idx + 1})",
                    text=window,
                    metadata={"route": f"/{route}"},
                )
            )

    return chunks


class _VisibleTextHTMLParser(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor skipping nav, footer, header, script, style."""

    SKIP_TAGS: frozenset[str] = frozenset(
        {"script", "style", "svg", "noscript", "nav", "footer", "header", "template"}
    )
    BLOCK_TAGS: frozenset[str] = frozenset(
        {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "div", "section", "article", "tr", "br"}
    )

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title" and self._skip_depth == 0:
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self.BLOCK_TAGS and self._skip_depth == 0:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = _clean_whitespace(data)
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        else:
            self.text_parts.append(cleaned + " ")


def extract_html_page_text(raw_html: str) -> tuple[str | None, str]:
    """Extract <title> and clean visible body text from rendered Next.js SSR/SSG HTML."""
    parser = _VisibleTextHTMLParser()
    parser.feed(raw_html)
    title = _clean_whitespace(" ".join(parser.title_parts)) or None
    lines = [_clean_whitespace(line) for line in "".join(parser.text_parts).splitlines()]
    non_empty = [line for line in lines if len(line) >= 3]
    # Remove consecutive duplicate lines
    deduped: list[str] = []
    for line in non_empty:
        if not deduped or deduped[-1] != line:
            deduped.append(line)
    return title, " ".join(deduped)


def parse_sitemap_urls(xml_text: str) -> list[str]:
    """Extract all <loc> URLs from a standard XML sitemap."""
    root = ET.fromstring(xml_text)
    urls: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("loc") and elem.text:
            url = elem.text.strip()
            if url:
                urls.append(url)
    return urls


def should_crawl_sitemap_url(url: str) -> bool:
    """Keep public site/marketing/blog pages; skip story/series pages owned by Postgres sync."""
    path = urlparse(url).path or "/"
    return not any(path.startswith(prefix) for prefix in SITEMAP_SKIP_PREFIXES)


CRAWLER_USER_AGENT = "MintMyStoryRAG-SiteIndexer/1.0 (indexing our own public pages)"


def _polite_get(
    client: httpx.Client,
    url: str,
    *,
    max_retries: int = 2,
    max_wait_s: float = 60.0,
) -> httpx.Response:
    """GET that honours Retry-After on 429/503 and gives up rather than hammering the server."""
    for attempt in range(max_retries + 1):
        resp = client.get(url)
        if resp.status_code not in (429, 503) or attempt == max_retries:
            resp.raise_for_status()
            return resp
        retry_after = resp.headers.get("Retry-After", "")
        wait = float(retry_after) if retry_after.isdigit() else 10.0 * (attempt + 1)
        wait = min(wait, max_wait_s)
        logger.warning("%s returned %s; waiting %.0fs before retry", url, resp.status_code, wait)
        time.sleep(wait)
    raise RuntimeError("unreachable")


def rewrite_fetch_origin(canonical_url: str, origin_override: str | None) -> str:
    """Rewrite scheme+host for fetching (e.g. http://localhost:3000) while keeping path/query."""
    if not origin_override:
        return canonical_url
    parsed = urlparse(canonical_url)
    base = origin_override.rstrip("/")
    path = parsed.path or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{base}{path}{query}"


def load_sitemap_site_chunks(
    sitemap_url: str,
    *,
    timeout: float = 20.0,
    max_pages: int = 100,
    delay_s: float = 1.5,
    origin_override: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[ChunkInput]:
    """Crawl rendered HTML pages listed in sitemap.xml (captures SSR/CMS/nested components).

    When ``origin_override`` is set (e.g. ``http://localhost:3000``), HTTP requests hit the
    local Next.js build while stored citation ``url`` values stay canonical (from ``<loc>``).
    """
    headers = {"User-Agent": CRAWLER_USER_AGENT}
    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers=headers,
        transport=transport,
    ) as client:
        sm_resp = _polite_get(client, sitemap_url)
        urls = [u for u in parse_sitemap_urls(sm_resp.text) if should_crawl_sitemap_url(u)]

        chunks: list[ChunkInput] = []
        for canonical_url in urls[:max_pages]:
            fetch_url = rewrite_fetch_origin(canonical_url, origin_override)
            try:
                if delay_s > 0:
                    time.sleep(delay_s)
                page_resp = _polite_get(client, fetch_url)
            except httpx.HTTPError as exc:
                logger.warning("Skipping %s during sitemap crawl: %s", fetch_url, exc)
                continue

            title, body = extract_html_page_text(page_resp.text)
            if len(body) < 40:
                continue

            path = urlparse(canonical_url).path.strip("/") or "home"
            doc_id = f"site_{re.sub(r'[^a-zA-Z0-9]+', '_', path).strip('_') or 'home'}"
            resolved_title = title or f"MintMyStory — {path}"

            for idx, window in enumerate(split_words_with_overlap(body)):
                chunks.append(
                    ChunkInput(
                        doc_id=doc_id,
                        source_type="site_page",
                        chunk_index=idx,
                        title=resolved_title,
                        url=canonical_url,
                        section=f"/{path} (part {idx + 1})",
                        text=window,
                        metadata={"route": f"/{path}", "ingested_via": "sitemap"},
                    )
                )

    return chunks
