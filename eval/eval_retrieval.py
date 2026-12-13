"""Evaluate BM25, dense, hybrid (RRF), and hybrid+rerank on hand-labeled eval/labels.jsonl."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from mintmystory_rag.config import get_settings
from mintmystory_rag.embeddings import BaseEmbedder, create_embedder
from mintmystory_rag.metrics import evaluate_rankings, reciprocal_rank
from mintmystory_rag.reranker import BaseReranker, RerankerError, create_reranker
from mintmystory_rag.retrieval import retrieve_chunks
from mintmystory_rag.schemas import RetrievalMode
from mintmystory_rag.storage import SQLiteIndexStore


class LabeledRAGQuery(BaseModel):
    """Single hand-labeled query in eval/labels.jsonl."""

    query_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    expect_refusal: bool = False


@dataclass(frozen=True)
class ModeSpec:
    name: str
    mode: RetrievalMode
    rerank: bool


ALL_MODES: tuple[ModeSpec, ...] = (
    ModeSpec(name="bm25", mode="bm25", rerank=False),
    ModeSpec(name="dense", mode="dense", rerank=False),
    ModeSpec(name="hybrid", mode="hybrid", rerank=False),
    ModeSpec(name="hybrid+rerank", mode="hybrid", rerank=True),
)


def load_labels(path: Path) -> list[LabeledRAGQuery]:
    labels: list[LabeledRAGQuery] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_num, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                labels.append(LabeledRAGQuery.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid label on line {line_num} of {path}: {exc}") from exc
    if not labels:
        raise ValueError(f"No labels found in {path}")
    return labels


def run_retrieval_eval(
    labels: list[LabeledRAGQuery],
    store: SQLiteIndexStore,
    embedder: BaseEmbedder,
    reranker: BaseReranker | None = None,
    *,
    ks: tuple[int, ...] = (3, 5, 10),
    rrf_k: int = 60,
    include_rerank: bool = True,
) -> tuple[dict[str, dict[str, float]], list[tuple[str, float, str]]]:
    """Run retrieval eval over answerable labeled queries across all 4 modes."""
    answerable = [item for item in labels if not item.expect_refusal and item.gold_chunk_ids]
    if not answerable:
        raise ValueError("No answerable queries with gold_chunk_ids found in labels.")

    chunks, embeddings = store.load_chunks_and_embeddings()
    modes = [m for m in ALL_MODES if include_rerank or not m.rerank]
    max_k = max(ks)
    summary: dict[str, dict[str, float]] = {}
    hybrid_per_query: list[tuple[str, float, str]] = []

    for spec in modes:
        rankings: list[tuple[list[str], set[str]]] = []
        for item in answerable:
            scored = retrieve_chunks(
                query=item.query,
                chunks=chunks,
                mode=spec.mode,
                top_k=max_k,
                rerank=spec.rerank,
                embedder=embedder if spec.mode in ("dense", "hybrid") else None,
                reranker=reranker if spec.rerank else None,
                rrf_k=rrf_k,
                chunk_embeddings=embeddings,
            )
            retrieved_ids = [s.chunk.chunk_id for s in scored]
            gold_set = set(item.gold_chunk_ids)
            rankings.append((retrieved_ids, gold_set))
            if spec.name == "hybrid":
                hybrid_per_query.append(
                    (item.query_id, reciprocal_rank(retrieved_ids, gold_set), item.query)
                )
        summary[spec.name] = evaluate_rankings(rankings, ks=ks)

    worst_hybrid = sorted(hybrid_per_query, key=lambda row: (row[1], row[0]))[:5]
    return summary, worst_hybrid


def format_markdown_table(summary: dict[str, dict[str, float]], num_queries: int) -> str:
    lines = [
        f"### Retrieval Evaluation ({num_queries} hand-labeled answerable queries)",
        "",
        "| Mode | Recall@3 | Recall@5 | Recall@10 | MRR | Hit@3 | Hit@5 | Hit@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode_name, metrics in summary.items():
        lines.append(
            f"| `{mode_name}` "
            f"| {metrics['recall@3']:.3f} "
            f"| {metrics['recall@5']:.3f} "
            f"| {metrics['recall@10']:.3f} "
            f"| {metrics['mrr']:.3f} "
            f"| {metrics['hit@3']:.3f} "
            f"| {metrics['hit@5']:.3f} "
            f"| {metrics['hit@10']:.3f} |"
        )
    return "\n".join(lines)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run retrieval eval on eval/labels.jsonl.")
    parser.add_argument("--db", type=Path, default=settings.sqlite_db_path)
    parser.add_argument("--labels", type=Path, default=Path("eval/labels.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("eval/retrieval_results.md"))
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--skip-rerank", action="store_true")
    args = parser.parse_args()

    labels = load_labels(args.labels)
    answerable_count = sum(1 for item in labels if not item.expect_refusal and item.gold_chunk_ids)
    store = SQLiteIndexStore(args.db)
    embedder = create_embedder(settings)
    reranker = None if args.skip_rerank else create_reranker(settings)

    try:
        summary, worst = run_retrieval_eval(
            labels=labels,
            store=store,
            embedder=embedder,
            reranker=reranker,
            rrf_k=settings.rrf_k,
            include_rerank=not args.skip_rerank,
        )
    except RerankerError as exc:
        raise SystemExit(f"{exc}\nRe-run with --skip-rerank or install [local].") from exc

    md = format_markdown_table(summary, num_queries=answerable_count)
    print(md)
    if worst:
        print("\nLowest-MRR hybrid queries (failure analysis):")
        for qid, mrr, q in worst:
            print(f"- {qid} (MRR={mrr:.3f}): {q}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md + "\n", encoding="utf-8")
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
