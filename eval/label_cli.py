"""Interactive IR-pooling CLI for hand-labeling MintMyStory RAG queries into eval/labels.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mintmystory_rag.config import get_settings
from mintmystory_rag.embeddings import create_embedder
from mintmystory_rag.retrieval import retrieve_chunks
from mintmystory_rag.schemas import Chunk
from mintmystory_rag.storage import SQLiteIndexStore


def _count_existing(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _parse_indices(raw: str, max_idx: int) -> list[int]:
    indices: list[int] = []
    for token in raw.replace(" ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        num = int(token)
        if num < 1 or num > max_idx:
            raise ValueError(f"Index {num} out of range 1..{max_idx}")
        if num not in indices:
            indices.append(num)
    return indices


def _print_pool(pool: list[Chunk]) -> None:
    print("\nCandidate pool (union of top BM25 + Dense):")
    print("-" * 90)
    for idx, c in enumerate(pool, start=1):
        snippet = c.text.replace("\n", " ")[:120]
        print(f"  [{idx:>2}] [{c.source_type:<9}] {c.title} ({c.section}) | {c.chunk_id}")
        print(f"       {c.url}")
        print(f'       "{snippet}..."')
    print("-" * 90)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Hand-label RAG eval queries into labels.jsonl.")
    parser.add_argument("--db", type=Path, default=settings.sqlite_db_path)
    parser.add_argument("--out", type=Path, default=Path("eval/labels.jsonl"))
    parser.add_argument("--pool-k", type=int, default=8)
    args = parser.parse_args()

    store = SQLiteIndexStore(args.db)
    chunks, embeddings = store.load_chunks_and_embeddings()
    if not chunks:
        raise SystemExit(f"Index {args.db} is empty. Run make ingest-site and make sync-catalog.")

    embedder = create_embedder(settings)
    count = _count_existing(args.out)
    print(f"Loaded {len(chunks)} chunks. Existing labels in {args.out}: {count}")
    print("Tip: mix pricing/features, story search, series lookup, and ~10-15 out-of-scope.")

    while True:
        query = input("\nEnter query (or 'q' to quit): ").strip()
        if not query or query.lower() == "q":
            break

        bm25_hits = retrieve_chunks(query, chunks, mode="bm25", top_k=args.pool_k)
        dense_hits = retrieve_chunks(
            query,
            chunks,
            mode="dense",
            top_k=args.pool_k,
            embedder=embedder,
            chunk_embeddings=embeddings,
        )

        # Interleave unique BM25 and dense candidates so neither retriever biases the display order
        pool: list[Chunk] = []
        seen: set[str] = set()
        for pair in zip(bm25_hits, dense_hits, strict=False):
            for scored in pair:
                if scored.chunk.chunk_id not in seen:
                    seen.add(scored.chunk.chunk_id)
                    pool.append(scored.chunk)

        _print_pool(pool)
        raw = input(
            "Gold chunk numbers (e.g. 1,3), '0' for out-of-scope refusal, or Enter to skip: "
        ).strip()
        if not raw:
            continue

        if raw == "0":
            gold_ids: list[str] = []
            expect_refusal = True
        else:
            try:
                chosen = _parse_indices(raw, len(pool))
            except ValueError as exc:
                print(f"Invalid selection: {exc}")
                continue
            if not chosen:
                continue
            gold_ids = [pool[i - 1].chunk_id for i in chosen]
            expect_refusal = False

        count += 1
        record = {
            "query_id": f"q_{count:03d}",
            "query": query,
            "gold_chunk_ids": gold_ids,
            "expect_refusal": expect_refusal,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        label_desc = "REFUSAL" if expect_refusal else f"{len(gold_ids)} gold chunk(s)"
        print(f"Saved {record['query_id']} ({label_desc}). Total labels: {count}")

    print(f"\nDone. Total labels in {args.out}: {_count_existing(args.out)}")


if __name__ == "__main__":
    main()
