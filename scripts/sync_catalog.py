"""Weekly Saturday-night incremental sync for public MintMyStory stories & series."""

from __future__ import annotations

import argparse
from pathlib import Path

from mintmystory_rag.catalog_connector import fetch_public_catalog_chunks
from mintmystory_rag.config import get_settings
from mintmystory_rag.embeddings import create_embedder
from mintmystory_rag.storage import SQLiteIndexStore
from mintmystory_rag.sync import sync_chunks


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Incrementally sync public stories and series from Postgres into SQLite."
    )
    parser.add_argument("--db", type=Path, default=settings.sqlite_db_path)
    parser.add_argument("--database-url", type=str, default=settings.database_url)
    parser.add_argument("--base-url", type=str, default=settings.site_base_url)
    args = parser.parse_args()

    inputs = fetch_public_catalog_chunks(
        database_url=args.database_url,
        base_url=args.base_url,
    )
    store = SQLiteIndexStore(args.db)
    embedder = create_embedder(settings)

    stats = sync_chunks(
        store,
        embedder,
        source_types=["story", "series"],
        incoming_inputs=inputs,
        run_label="weekly_catalog",
    )
    print(
        f"Catalog sync [{stats.run_id}] status={stats.status}: "
        f"added={stats.chunks_added}, updated={stats.chunks_updated}, "
        f"unchanged={stats.chunks_unchanged}, deleted={stats.chunks_deleted}"
    )
    print("Index totals:", store.count_by_source_type())


if __name__ == "__main__":
    main()
