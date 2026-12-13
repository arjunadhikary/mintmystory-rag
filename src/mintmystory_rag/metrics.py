from __future__ import annotations

from collections.abc import Sequence


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int) -> float:
    """Fraction of gold facts recovered within the top-k retrieved results."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not gold_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & gold_ids) / len(gold_ids)


def hit_at_k(retrieved_ids: Sequence[str], gold_ids: set[str], k: int) -> float:
    """1.0 if at least one gold fact appears in top-k, else 0.0."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not gold_ids:
        return 0.0
    return 1.0 if any(doc_id in gold_ids for doc_id in retrieved_ids[:k]) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], gold_ids: set[str]) -> float:
    """1 / rank of the first relevant fact (1-indexed), or 0.0 if none is retrieved."""
    if not gold_ids:
        return 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold_ids:
            return 1.0 / rank
    return 0.0


def evaluate_rankings(
    rankings: Sequence[tuple[Sequence[str], set[str]]],
    ks: tuple[int, ...] = (3, 5, 10),
) -> dict[str, float]:
    """Compute macro-averaged Recall@k, MRR, and Hit Rate@k across queries."""
    if not rankings:
        metrics = {f"recall@{k}": 0.0 for k in ks}
        metrics["mrr"] = 0.0
        for k in ks:
            metrics[f"hit@{k}"] = 0.0
        return metrics

    n = len(rankings)
    results: dict[str, float] = {}
    for k in ks:
        results[f"recall@{k}"] = sum(recall_at_k(ret, gold, k) for ret, gold in rankings) / n
    results["mrr"] = sum(reciprocal_rank(ret, gold) for ret, gold in rankings) / n
    for k in ks:
        results[f"hit@{k}"] = sum(hit_at_k(ret, gold, k) for ret, gold in rankings) / n
    return results
