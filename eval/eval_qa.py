"""Evaluate groundedness (citation faithfulness), refusal accuracy, latency, and cost."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from eval_retrieval import LabeledRAGQuery, load_labels
from mintmystory_rag.config import get_settings
from mintmystory_rag.embeddings import BaseEmbedder, create_embedder
from mintmystory_rag.llm import BaseLLMClient, create_llm_client
from mintmystory_rag.qa import answer_question
from mintmystory_rag.retrieval import retrieve_chunks
from mintmystory_rag.schemas import AskResponse, Chunk, ScoredChunk
from mintmystory_rag.storage import SQLiteIndexStore

FAITHFULNESS_SYSTEM_PROMPT = """You are a strict citation-faithfulness judge.
Given a user question, the assistant's answer, and the cited source chunks, decide whether
EVERY factual claim in the assistant's answer is directly supported by the cited chunks.
Return ONLY valid JSON:
{
  "faithful": true,
  "explanation": "one-sentence justification"
}
Rules:
- Mark faithful=false if the answer invents prices, features, titles, or claims not in citations.
"""


class FaithfulnessVerdict(BaseModel):
    faithful: bool
    explanation: str = Field(..., min_length=1)


class QAEvalRecord(BaseModel):
    query_id: str
    query: str
    expect_refusal: bool
    grounded: bool
    answer: str
    cited_urls: list[str]
    top_dense_score: float | None
    judge_faithful: bool | None = None
    judge_explanation: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def _model_family(model_name: str) -> str:
    return model_name.lower().split("/")[0].split("-")[0]


def judge_faithfulness(
    question: str,
    response: AskResponse,
    judge_client: BaseLLMClient,
    *,
    chunk_by_id: dict[str, Chunk] | None = None,
    max_retries: int = 1,
) -> FaithfulnessVerdict:
    cites = [
        {
            "title": c.title,
            "url": c.url,
            "section": c.section,
            "text": (
                chunk_by_id[c.chunk_id].text
                if chunk_by_id and c.chunk_id in chunk_by_id
                else c.source_text
            ),
        }
        for c in response.citations
    ]
    base_prompt = (
        f"Question: {question}\n\n"
        f"Assistant answer: {response.answer}\n\n"
        f"Cited chunks:\n{json.dumps(cites, indent=2)}"
    )
    prompt = base_prompt
    last_err: Exception | None = None

    for _attempt in range(max_retries + 1):
        resp = judge_client.complete(
            system_prompt=FAITHFULNESS_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.0,
            json_mode=True,
        )
        try:
            return FaithfulnessVerdict.model_validate_json(_strip_fences(resp.text))
        except ValidationError as exc:
            last_err = exc
            prompt = f"{base_prompt}\n\nInvalid JSON: {exc}. Return only valid JSON."

    raise RuntimeError(f"Faithfulness judge failed: {last_err}")


def run_qa_eval(
    labels: list[LabeledRAGQuery],
    store: SQLiteIndexStore,
    embedder: BaseEmbedder,
    llm_client: BaseLLMClient,
    judge_client: BaseLLMClient,
    *,
    top_k: int = 5,
    rrf_k: int = 60,
    min_dense_score: float = 0.32,
    delay: float = 0.0,
) -> list[QAEvalRecord]:
    chunks, embeddings = store.load_chunks_and_embeddings()
    chunk_by_id = {c.chunk_id: c for c in chunks}
    records: list[QAEvalRecord] = []

    for idx, item in enumerate(labels, start=1):
        scored: list[ScoredChunk] = retrieve_chunks(
            query=item.query,
            chunks=chunks,
            mode="hybrid",
            top_k=top_k,
            embedder=embedder,
            rrf_k=rrf_k,
            chunk_embeddings=embeddings,
        )
        dense_vals = [s.dense_score for s in scored if s.dense_score is not None]
        top_dense = max(dense_vals) if dense_vals else None

        ans = answer_question(
            question=item.query,
            scored_chunks=scored,
            llm_client=llm_client,
            min_dense_score=min_dense_score,
        )

        judge_faithful: bool | None = None
        judge_expl = ""
        if ans.grounded:
            verdict = judge_faithfulness(item.query, ans, judge_client, chunk_by_id=chunk_by_id)
            judge_faithful = verdict.faithful
            judge_expl = verdict.explanation

        records.append(
            QAEvalRecord(
                query_id=item.query_id,
                query=item.query,
                expect_refusal=item.expect_refusal,
                grounded=ans.grounded,
                answer=ans.answer,
                cited_urls=[c.url for c in ans.citations],
                top_dense_score=top_dense,
                judge_faithful=judge_faithful,
                judge_explanation=judge_expl,
                latency_ms=ans.latency_ms,
                prompt_tokens=ans.prompt_tokens,
                completion_tokens=ans.completion_tokens,
            )
        )
        if delay > 0:
            status = "REFUSED" if not ans.grounded else f"FAITHFUL={judge_faithful}"
            print(
                f"[{idx}/{len(labels)}] {item.query_id} ({status}): {item.query[:55]}",
                flush=True,
            )
            if idx < len(labels):
                time.sleep(delay)

    return records


def compute_cohens_kappa(pairs: list[tuple[bool, bool]]) -> dict[str, float]:
    n = len(pairs)
    if n == 0:
        return {"n": 0.0, "agreement": 0.0, "cohens_kappa": 0.0}
    tp = sum(1 for j, h in pairs if j and h)
    tn = sum(1 for j, h in pairs if not j and not h)
    fp = sum(1 for j, h in pairs if j and not h)
    fn = sum(1 for j, h in pairs if not j and h)
    p_o = (tp + tn) / n
    p_e = ((tp + fp) / n) * ((tp + fn) / n) + ((tn + fn) / n) * ((tn + fp) / n)
    kappa = 1.0 if p_e == 1.0 else (p_o - p_e) / (1.0 - p_e)
    return {"n": float(n), "agreement": p_o, "cohens_kappa": kappa}


def format_qa_report(
    records: list[QAEvalRecord],
    *,
    input_cost_per_1m: float = 0.10,
    output_cost_per_1m: float = 0.40,
    agreement: dict[str, float] | None = None,
) -> str:
    oos = [r for r in records if r.expect_refusal]
    ans = [r for r in records if not r.expect_refusal]
    grounded_ans = [r for r in ans if r.grounded and r.judge_faithful is not None]

    refusal_acc = (sum(1 for r in oos if not r.grounded) / len(oos) * 100.0) if oos else 0.0
    false_refusal = (sum(1 for r in ans if not r.grounded) / len(ans) * 100.0) if ans else 0.0
    faithfulness = (
        sum(1 for r in grounded_ans if r.judge_faithful) / len(grounded_ans) * 100.0
        if grounded_ans
        else 0.0
    )

    latencies = [r.latency_ms for r in records]
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    total_in = sum(r.prompt_tokens for r in records)
    total_out = sum(r.completion_tokens for r in records)
    cost_total = (total_in / 1e6) * input_cost_per_1m + (total_out / 1e6) * output_cost_per_1m
    cost_per_1k = (cost_total / len(records)) * 1000.0 if records else 0.0

    lines = [
        f"### Groundedness & Refusal Evaluation ({len(records)} queries)",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Answerable queries | {len(ans)} |",
        f"| Out-of-scope queries | {len(oos)} |",
        f"| Citation faithfulness (cross-family judge) | {faithfulness:.1f}% |",
        f"| Out-of-scope refusal accuracy | {refusal_acc:.1f}% |",
        f"| False refusal rate (answerable) | {false_refusal:.1f}% |",
        f"| Latency p50 / p95 (ms) | {p50:.0f} / {p95:.0f} |",
        f"| Est. LLM cost / 1,000 queries | ${cost_per_1k:.4f} |",
    ]
    if agreement and agreement["n"] > 0:
        lines.extend(
            [
                "",
                f"### Judge-Human Faithfulness Agreement ({int(agreement['n'])} hand-checked)",
                "",
                "| Exact Agreement | Cohen's Kappa |",
                "| ---: | ---: |",
                f"| {agreement['agreement'] * 100:.1f}% | {agreement['cohens_kappa']:.3f} |",
            ]
        )
    return "\n".join(lines)


def write_manual_review_csv(
    records: list[QAEvalRecord],
    out_path: Path,
    *,
    sample_size: int = 20,
    seed: int = 42,
) -> int:
    judged = [r for r in records if r.judge_faithful is not None]
    rng = random.Random(seed)
    sampled = rng.sample(judged, k=min(sample_size, len(judged)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "query_id",
        "query",
        "answer",
        "cited_urls",
        "judge_faithful",
        "judge_explanation",
        "human_faithful",
        "human_notes",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in sampled:
            writer.writerow(
                {
                    "query_id": r.query_id,
                    "query": r.query,
                    "answer": r.answer,
                    "cited_urls": "; ".join(r.cited_urls),
                    "judge_faithful": str(r.judge_faithful).lower(),
                    "judge_explanation": r.judge_explanation,
                    "human_faithful": "",
                    "human_notes": "",
                }
            )
    return len(sampled)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run groundedness & refusal QA evaluation.")
    parser.add_argument("--db", type=Path, default=settings.sqlite_db_path)
    parser.add_argument("--labels", type=Path, default=Path("eval/labels.jsonl"))
    parser.add_argument("--verdicts-out", type=Path, default=Path("eval/qa_verdicts.jsonl"))
    parser.add_argument("--review-csv", type=Path, default=Path("eval/qa_manual_review.csv"))
    parser.add_argument("--report-out", type=Path, default=Path("eval/qa_report.md"))
    parser.add_argument("--allow-same-family", action="store_true")
    parser.add_argument("--delay", type=float, default=2.0)
    args = parser.parse_args()

    if not args.allow_same_family:
        if _model_family(settings.llm_model) == _model_family(settings.judge_llm_model):
            raise SystemExit(
                f"Generator ({settings.llm_model}) and judge ({settings.judge_llm_model}) share "
                "a model family. Configure JUDGE_LLM_* to a different family or pass "
                "--allow-same-family."
            )

    labels = load_labels(args.labels)
    store = SQLiteIndexStore(args.db)
    embedder = create_embedder(settings)
    llm_client = create_llm_client(
        provider=settings.llm_provider,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )
    judge_client = create_llm_client(
        provider=settings.judge_llm_provider,
        model=settings.judge_llm_model,
        api_key=settings.judge_llm_api_key,
        base_url=settings.judge_llm_base_url,
    )

    records = run_qa_eval(
        labels=labels,
        store=store,
        embedder=embedder,
        llm_client=llm_client,
        judge_client=judge_client,
        rrf_k=settings.rrf_k,
        min_dense_score=settings.ask_min_dense_score,
        delay=args.delay,
    )

    args.verdicts_out.parent.mkdir(parents=True, exist_ok=True)
    args.verdicts_out.write_text(
        "\n".join(r.model_dump_json() for r in records) + "\n",
        encoding="utf-8",
    )
    n_sampled = write_manual_review_csv(records, args.review_csv)

    report = format_qa_report(
        records,
        input_cost_per_1m=settings.llm_input_cost_per_1m,
        output_cost_per_1m=settings.llm_output_cost_per_1m,
    )
    print(report)
    print(f"\nExported {n_sampled} judged answers to {args.review_csv} for manual review.")
    args.report_out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
