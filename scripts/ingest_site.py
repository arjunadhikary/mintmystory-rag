"""Ingest MintMyStory site pages incrementally from local Next.js source OR live sitemap.xml."""

from __future__ import annotations

import argparse
from pathlib import Path

from mintmystory_rag.config import get_settings
from mintmystory_rag.embeddings import create_embedder
from mintmystory_rag.site_connector import load_mintmystory_site_chunks, load_sitemap_site_chunks
from mintmystory_rag.storage import SQLiteIndexStore
from mintmystory_rag.sync import sync_chunks


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Incrementally sync MintMyStory site docs.")
    parser.add_argument(
        "--source",
        choices=["local", "sitemap"],
        default="local",
        help="Read from local apps/web/src ('local') or crawl rendered HTML via sitemap.xml.",
    )
    parser.add_argument("--web-src", type=Path, default=settings.site_web_src_dir)
    parser.add_argument("--base-url", type=str, default=settings.site_base_url)
    parser.add_argument(
        "--sitemap-url",
        type=str,
        default=f"{settings.site_base_url.rstrip('/')}/sitemap.xml",
    )
    parser.add_argument(
        "--origin-override",
        type=str,
        default=None,
        help=(
            "Fetch sitemap pages from this origin (e.g. http://localhost:3000) "
            "while storing canonical https://mintmystory.com URLs in citations."
        ),
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Seconds between page fetches (defaults to 0.05 with --origin-override, else 1.5).",
    )
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--db", type=Path, default=settings.sqlite_db_path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and summarize chunks without embedding or writing to SQLite.",
    )
    args = parser.parse_args()

    if args.source == "sitemap":
        delay_s = args.delay if args.delay is not None else (0.05 if args.origin_override else 1.5)
        inputs = load_sitemap_site_chunks(
            args.sitemap_url,
            max_pages=args.max_pages,
            delay_s=delay_s,
            origin_override=args.origin_override,
        )
        run_label = "site_sitemap"
    else:
        inputs = load_mintmystory_site_chunks(args.web_src, base_url=args.base_url)
        run_label = "site_pages"

    if args.dry_run:
        docs: dict[str, int] = {}
        for item in inputs:
            docs[item.doc_id] = docs.get(item.doc_id, 0) + 1
        print(f"[dry-run:{args.source}] {len(inputs)} chunks across {len(docs)} documents")
        for doc_id, count in sorted(docs.items()):
            print(f"  {doc_id}: {count}")
        return

    store = SQLiteIndexStore(args.db)
    embedder = create_embedder(settings)

    stats = sync_chunks(
        store,
        embedder,
        source_types=["site_page"],
        incoming_inputs=inputs,
        run_label=run_label,
    )
    print(
        f"Site sync ({args.source}) [{stats.run_id}] status={stats.status}: "
        f"added={stats.chunks_added}, updated={stats.chunks_updated}, "
        f"unchanged={stats.chunks_unchanged}, deleted={stats.chunks_deleted}"
    )
    print("Index totals:", store.count_by_source_type())


if __name__ == "__main__":
    main()
