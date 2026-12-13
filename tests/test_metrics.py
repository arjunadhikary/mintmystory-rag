from __future__ import annotations

import pytest

from mintmystory_rag.metrics import evaluate_rankings, hit_at_k, recall_at_k, reciprocal_rank


def test_metrics_recall_mrr_and_hit_rate() -> None:
    retrieved = ["chk_1", "chk_2", "chk_3", "chk_4"]
    gold = {"chk_2", "chk_4"}

    assert recall_at_k(retrieved, gold, k=3) == pytest.approx(0.5)
    assert hit_at_k(retrieved, gold, k=3) == pytest.approx(1.0)
    assert reciprocal_rank(retrieved, gold) == pytest.approx(0.5)

    summary = evaluate_rankings([(retrieved, gold)], ks=(3, 5, 10))
    assert summary["recall@3"] == pytest.approx(0.5)
    assert summary["recall@5"] == pytest.approx(1.0)
    assert summary["mrr"] == pytest.approx(0.5)
    assert summary["hit@3"] == pytest.approx(1.0)
