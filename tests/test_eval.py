from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval_qa import (
    compute_cohens_kappa,
    format_qa_report,
    run_qa_eval,
    write_manual_review_csv,
)
from eval_retrieval import format_markdown_table, load_labels, run_retrieval_eval
from mintmystory_rag.embeddings import BaseEmbedder
from mintmystory_rag.llm import BaseLLMClient, LLMResponse
from mintmystory_rag.reranker import BaseReranker
from mintmystory_rag.schemas import ChunkInput
from mintmystory_rag.storage import SQLiteIndexStore
from mintmystory_rag.sync import sync_chunks


class EvalEmbedder(BaseEmbedder):
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            vec = [
                1.0 if any(w in low for w in ("pricing", "plan", "cost", "pro")) else 0.0,
                1.0 if any(w in low for w in ("dragon", "ignis", "cinnamon")) else 0.0,
            ]
            norm = float(np.linalg.norm(vec))
            rows.append([v / norm for v in vec] if norm > 0.0 else vec)
        return np.asarray(rows, dtype=np.float32)


class EvalReranker(BaseReranker):
    def score(self, query: str, documents: list[str]) -> list[float]:
        q = set(query.lower().split())
        return [float(len(q & set(d.lower().split()))) for d in documents]


class StubLLM(BaseLLMClient):
    def __init__(self, response_obj: dict) -> None:
        self.payload = json.dumps(response_obj)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            text=self.payload,
            model="stub",
            prompt_tokens=100,
            completion_tokens=30,
            latency_ms=50.0,
        )


def test_eval_retrieval_and_eval_qa_end_to_end(tmp_path: Path) -> None:
    store = SQLiteIndexStore(tmp_path / "eval.db")
    embedder = EvalEmbedder()
    inputs = [
        ChunkInput(
            doc_id="pricing",
            source_type="site_page",
            title="MintMyStory Pricing",
            url="https://mintmystory.com/pricing",
            section="Pro Plan",
            text="Pro plan costs $19.99 per month.",
        ),
        ChunkInput(
            doc_id="story_ignis",
            source_type="story",
            title="Ignis the Dragon",
            url="https://mintmystory.com/story/ignis",
            section="story_catalog",
            text="Ignis is a dragon who bakes cinnamon crusts.",
        ),
    ]
    sync_chunks(
        store,
        embedder,
        source_types=["site_page", "story"],
        incoming_inputs=inputs,
        run_label="eval_setup",
    )
    chunks, _ = store.load_chunks_and_embeddings()
    id_by_doc = {c.doc_id: c.chunk_id for c in chunks}

    labels_path = tmp_path / "labels.jsonl"
    rows = [
        {
            "query_id": "q_001",
            "query": "What does the Pro plan cost?",
            "gold_chunk_ids": [id_by_doc["pricing"]],
            "expect_refusal": False,
        },
        {
            "query_id": "q_002",
            "query": "Do you have a story about a dragon?",
            "gold_chunk_ids": [id_by_doc["story_ignis"]],
            "expect_refusal": False,
        },
        {
            "query_id": "q_003",
            "query": "What is the weather on Mars?",
            "gold_chunk_ids": [],
            "expect_refusal": True,
        },
    ]
    labels_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    labels = load_labels(labels_path)

    summary, worst = run_retrieval_eval(
        labels=labels,
        store=store,
        embedder=embedder,
        reranker=EvalReranker(),
        include_rerank=True,
    )
    assert set(summary.keys()) == {"bm25", "dense", "hybrid", "hybrid+rerank"}
    assert summary["hybrid"]["recall@3"] == pytest.approx(1.0)
    assert len(worst) == 2
    assert "| `hybrid+rerank` |" in format_markdown_table(summary, num_queries=2)

    qa_llm = StubLLM(
        {
            "grounded": True,
            "answer": "Pro plan costs $19.99/month.",
            "cited_chunk_ids": [id_by_doc["pricing"]],
        }
    )
    judge_llm = StubLLM({"faithful": True, "explanation": "Directly supported by pricing chunk."})
    qa_records = run_qa_eval(
        labels=labels,
        store=store,
        embedder=embedder,
        llm_client=qa_llm,
        judge_client=judge_llm,
        min_dense_score=0.35,
    )
    assert len(qa_records) == 3
    # q_003 (Mars weather) must be refused
    assert qa_records[2].grounded is False

    csv_path = tmp_path / "qa_review.csv"
    written = write_manual_review_csv(qa_records, csv_path, sample_size=20)
    assert written >= 1
    assert csv_path.exists()

    kappa = compute_cohens_kappa([(True, True), (False, False)])
    report = format_qa_report(qa_records, agreement=kappa)
    assert "Out-of-scope refusal accuracy | 100.0%" in report
    assert "Cohen's Kappa" in report
