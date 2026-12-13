from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from mintmystory_rag.schemas import ChunkInput


class CatalogSyncError(RuntimeError):
    """Raised when the live MintMyStory Postgres catalog cannot be queried."""


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def fetch_public_catalog_chunks(
    database_url: str,
    *,
    base_url: str = "https://mintmystory.com",
    max_story_excerpt_chars: int = 900,
) -> list[ChunkInput]:
    """Fetch all public stories and public series from Postgres (strictly zero user PII)."""
    if not database_url:
        raise CatalogSyncError("DATABASE_URL is required to sync the live MintMyStory catalog.")

    try:
        import psycopg
    except ImportError as exc:
        raise CatalogSyncError(
            'Postgres sync requires psycopg. Install with: uv pip install -e ".[postgres]"'
        ) from exc

    chunks: list[ChunkInput] = []
    base = base_url.rstrip("/")

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            # 1. Public series (no user_id selected)
            cur.execute(
                """
                SELECT id::text, title, slug, description
                FROM series
                WHERE is_public = true
                ORDER BY created_at DESC
                """
            )
            series_rows = cur.fetchall()
            series_title_by_id: dict[str, str] = {}

            # 2. Public completed stories (public handle u.username only; zero private user PII)
            cur.execute(
                """
                SELECT
                    s.id::text,
                    s.title,
                    s.slug,
                    s.description,
                    s.category,
                    s.niche,
                    s.template,
                    COALESCE(s.language, 'en') AS language,
                    s.series_id::text,
                    s.episode_number,
                    u.username
                FROM stories s
                LEFT JOIN users u ON u.id = s.user_id
                WHERE (s.is_public = true OR s.visibility = 'public')
                  AND s.status = 'completed'
                ORDER BY s.created_at DESC
                """
            )
            story_rows = cur.fetchall()

            story_ids = [row[0] for row in story_rows]
            pages_by_story: dict[str, list[tuple[int, str]]] = defaultdict(list)

            if story_ids:
                cur.execute(
                    """
                    SELECT story_id::text, page_number, text
                    FROM pages
                    WHERE story_id::text = ANY(%s)
                      AND page_number >= 1
                      AND text IS NOT NULL
                      AND length(trim(text)) > 0
                    ORDER BY story_id, page_number ASC
                    """,
                    (story_ids,),
                )
                for sid, pnum, text in cur.fetchall():
                    pages_by_story[sid].append((int(pnum), _clean_text(text)))

    episodes_by_series: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for row in story_rows:
        _, title, _, _, _, _, _, _, series_id, ep_num, _ = row
        if series_id:
            episodes_by_series[series_id].append((int(ep_num or 0), _clean_text(title)))

    # Build series chunks
    for sid, title, slug, description in series_rows:
        clean_title = _clean_text(title) or "Untitled Series"
        series_title_by_id[sid] = clean_title
        clean_desc = _clean_text(description)
        eps = sorted(episodes_by_series.get(sid, []), key=lambda item: item[0])

        parts = [f"Story Series: {clean_title}."]
        if clean_desc:
            parts.append(f"Description: {clean_desc}")
        if eps:
            ep_list = "; ".join(
                f"Episode {num}: {ep_title}" if num > 0 else ep_title for num, ep_title in eps
            )
            parts.append(f"Episodes ({len(eps)} total): {ep_list}.")

        url = f"{base}/series/{slug}" if slug else f"{base}/series"
        chunks.append(
            ChunkInput(
                doc_id=f"series_{sid}",
                source_type="series",
                chunk_index=0,
                title=clean_title,
                url=url,
                section="series_overview",
                text=" ".join(parts),
                metadata={"series_id": sid, "slug": slug, "episode_count": len(eps)},
            )
        )

    # Build public story chunks
    for row in story_rows:
        (
            story_id,
            title,
            slug,
            description,
            category,
            niche,
            template,
            language,
            series_id,
            episode_number,
            username,
        ) = row

        clean_title = _clean_text(title) or "Untitled Story"
        clean_desc = _clean_text(description)
        story_pages = pages_by_story.get(story_id, [])

        meta_bits: list[str] = []
        if category:
            meta_bits.append(f"Category: {category}")
        if niche:
            meta_bits.append(f"Niche: {niche}")
        if template:
            meta_bits.append(f"Template: {template}")
        if language:
            meta_bits.append(f"Language: {language}")
        if story_pages:
            meta_bits.append(f"Text pages: {len(story_pages)}")
        if series_id and series_id in series_title_by_id:
            ep_label = f" (Episode {episode_number})" if episode_number else ""
            meta_bits.append(f"Part of series: {series_title_by_id[series_id]}{ep_label}")

        parts = [f"Story Title: {clean_title}."]
        if meta_bits:
            parts.append(" | ".join(meta_bits) + ".")
        if clean_desc:
            parts.append(f"Summary: {clean_desc}")

        if story_pages:
            joined = " ".join(txt for _, txt in story_pages)
            excerpt = (
                joined[:max_story_excerpt_chars].rstrip() + "..."
                if len(joined) > max_story_excerpt_chars
                else joined
            )
            parts.append(f"Story excerpt: {excerpt}")

        meta: dict[str, Any] = {
            "story_id": story_id,
            "slug": slug,
            "category": category,
            "niche": niche,
            "template": template,
            "language": language,
            "page_count": len(story_pages),
        }
        clean_user = _clean_text(username).lstrip("@")
        clean_slug = _clean_text(slug)
        url = (
            f"{base}/@{clean_user}/{clean_slug}"
            if clean_user and clean_slug
            else f"{base}/story/{story_id}"
        )
        chunks.append(
            ChunkInput(
                doc_id=f"story_{story_id}",
                source_type="story",
                chunk_index=0,
                title=clean_title,
                url=url,
                section="story_catalog",
                text=" ".join(parts),
                metadata=meta,
            )
        )

    return chunks
