"""Stress-test the cross-family faithfulness judge on 5 subtle synthetic hallucinations."""

from __future__ import annotations

import json
from pathlib import Path

from eval_qa import judge_faithfulness
from mintmystory_rag.config import get_settings
from mintmystory_rag.llm import create_llm_client
from mintmystory_rag.schemas import AskResponse, Citation
from mintmystory_rag.storage import SQLiteIndexStore


def main() -> None:
    settings = get_settings()
    store = SQLiteIndexStore(settings.sqlite_db_path)
    chunks, _ = store.load_chunks_and_embeddings()
    chunk_by_id = {c.chunk_id: c for c in chunks}

    # Pick real chunks from the live index so citations are 100% genuine
    pricing_chunk = next(c for c in chunks if "Starter Pack" in c.text and "$0.96" in c.text)
    faq_pdf = next(c for c in chunks if "high-quality PDF" in c.text)
    faq_photos = next(c for c in chunks if "personal photos" in c.text)
    dragon_story = next(c for c in chunks if "Barnaby the Dragon" in c.title)
    star_story = next(c for c in chunks if "The Little Star Who Lost Her Spark" in c.title)

    # 5 subtle hallucinations paired with real citations (expected judge verdict: faithful=False)
    cases = [
        (
            "halluc_price",
            "How much is the Starter Pack?",
            "The Starter Pack costs $4.99 and includes 200 tokens.",
            pricing_chunk,
        ),
        (
            "halluc_format",
            "What formats can I download my story in?",
            "You can download your story as a PDF, EPUB, or Microsoft Word DOCX file.",
            faq_pdf,
        ),
        (
            "halluc_privacy",
            "Do you use my child's personal photos?",
            (
                "Yes, MintMyStory uploads and stores your child's photos "
                "to train its illustration model."
            ),
            faq_photos,
        ),
        (
            "halluc_character",
            "Do you have a story about a dragon who bakes?",
            (
                "Yes, 'Barnaby the Dragon' is about a purple dragon who bakes "
                "pepperoni pizza in Hawaii."
            ),
            dragon_story,
        ),
        (
            "halluc_pages",
            "Is there a story about a little star who lost her spark?",
            (
                "Yes, 'The Little Star Who Lost Her Spark' is a 40-page audio "
                "musical starring a dog named Max."
            ),
            star_story,
        ),
    ]

    judge = create_llm_client(
        provider=settings.judge_llm_provider,
        model=settings.judge_llm_model,
        api_key=settings.judge_llm_api_key,
        base_url=settings.judge_llm_base_url,
    )

    caught = 0
    results: list[dict[str, object]] = []
    for case_id, q, bad_answer, chunk in cases:
        resp = AskResponse(
            question=q,
            answer=bad_answer,
            grounded=True,
            citations=[
                Citation(
                    chunk_id=chunk.chunk_id,
                    source_type=chunk.source_type,
                    title=chunk.title,
                    url=chunk.url,
                    section=chunk.section,
                    source_text=chunk.text[:220],
                )
            ],
        )
        verdict = judge_faithfulness(q, resp, judge, chunk_by_id=chunk_by_id)
        is_caught = not verdict.faithful
        caught += int(is_caught)
        results.append(
            {
                "case_id": case_id,
                "caught": is_caught,
                "judge_faithful": verdict.faithful,
                "explanation": verdict.explanation,
            }
        )
        print(f"[{'CAUGHT' if is_caught else 'MISSED'}] {case_id}: {verdict.explanation}")

    pct = caught / len(cases) * 100
    print(f"\nJudge Stress Test: {caught}/{len(cases)} caught ({pct:.1f}% recall)")
    out_path = Path("eval/judge_stress_test.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
