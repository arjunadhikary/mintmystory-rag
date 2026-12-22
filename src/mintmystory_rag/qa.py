from __future__ import annotations

import json
import re
from collections.abc import Sequence

from pydantic import BaseModel, Field, ValidationError

from mintmystory_rag.llm import BaseLLMClient
from mintmystory_rag.schemas import AskResponse, Citation, ScoredChunk

REFUSAL_ANSWER = (
    "I don't have verified information about that in MintMyStory's docs or public catalog."
)

_GREETING_INPUTS: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "hi there",
        "hey there",
        "hello there",
        "good morning",
        "good afternoon",
        "good evening",
        "hola",
        "bonjour",
        "salut",
        "coucou",
        "hallo",
        "guten tag",
        "namaste",
        "ciao",
        "ola",
        "olá",
        "yo",
    }
)
_THANKS_INPUTS: frozenset[str] = frozenset(
    {
        "thanks",
        "thank you",
        "thx",
        "ty",
        "thanks a lot",
        "thank you so much",
        "appreciate it",
        "merci",
        "danke",
        "gracias",
    }
)
_HELP_INPUTS: frozenset[str] = frozenset(
    {"help", "what can you do", "who are you", "what are you", "how can you help"}
)


def match_conversational_reply(question: str) -> str | None:
    """Return a friendly, zero-token reply for simple greetings/thanks/help, else None."""
    normalized = re.sub(r"\s+", " ", question.strip().lower()).strip("?!., ")
    if normalized in _GREETING_INPUTS:
        return (
            "Hi! I'm the MintMyStory Assistant. Ask me about pricing plans, PDF printing, "
            "child privacy, or search our public storybook library."
        )
    if normalized in _THANKS_INPUTS:
        return "You're welcome! Let me know if you have any other questions about MintMyStory."
    if normalized in _HELP_INPUTS:
        return (
            "I can answer questions about MintMyStory pricing, features, PDF exports, privacy, "
            "and help you discover stories or series in our public catalog."
        )
    return None

QA_SYSTEM_PROMPT = """You are the grounded MintMyStory Knowledge & Catalog Assistant.
Answer the user's question using ONLY the provided MintMyStory docs, pricing, stories, and series.
Return ONLY valid JSON matching this exact schema:
{
  "grounded": true,
  "answer": "concise, helpful 1-4 sentence answer",
  "cited_chunk_ids": ["chk_1234567890ab"]
}
Rules:
- Use ONLY facts explicitly stated in the provided context chunks.
- Always include exact prices, token counts, and key plan/story details when present in the context.
- Format multi-item lists (pricing plans, matching stories) cleanly with short bullet points.
- NEVER invent prices, plan limits, features, or stories that are not in the provided chunks.
- If the provided chunks do not answer the question, set "grounded" to false, set "answer" to
  "I don't have verified information about that in MintMyStory's docs or public catalog.",
  and set "cited_chunk_ids" to [].
- Only include chunk_ids that appear in the provided list.
"""


class _QALLMOutput(BaseModel):
    grounded: bool
    answer: str = Field(..., min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def _short_quote(text: str, max_len: int = 220) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def answer_question_with_meta(
    question: str,
    scored_chunks: Sequence[ScoredChunk],
    llm_client: BaseLLMClient,
    *,
    min_dense_score: float = 0.32,
) -> tuple[AskResponse, dict[str, object]]:
    """Answer strictly from retrieved chunks and return trace metadata alongside AskResponse."""
    dense_scores = [s.dense_score for s in scored_chunks if s.dense_score is not None]
    top_dense = max(dense_scores) if dense_scores else None

    if not scored_chunks:
        return (
            AskResponse(
                question=question,
                answer=REFUSAL_ANSWER,
                grounded=False,
                citations=[],
            ),
            {
                "top_dense_score": top_dense,
                "refusal_reason": "no_chunks",
                "llm_model": None,
            },
        )

    # Gate 1: Refuse before calling the LLM if dense cosine similarity is below threshold
    if top_dense is not None and top_dense < min_dense_score:
        return (
            AskResponse(
                question=question,
                answer=REFUSAL_ANSWER,
                grounded=False,
                citations=[],
            ),
            {
                "top_dense_score": top_dense,
                "refusal_reason": "gate1_low_dense",
                "llm_model": None,
            },
        )

    chunk_by_id = {s.chunk.chunk_id: s.chunk for s in scored_chunks}
    context_payload = [
        {
            "chunk_id": s.chunk.chunk_id,
            "source_type": s.chunk.source_type,
            "title": s.chunk.title,
            "url": s.chunk.url,
            "section": s.chunk.section,
            "text": s.chunk.text,
        }
        for s in scored_chunks
    ]
    user_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved MintMyStory context:\n{json.dumps(context_payload, indent=2)}"
    )

    resp = llm_client.complete(
        system_prompt=QA_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.0,
        json_mode=True,
    )
    cleaned = _strip_fences(resp.text)

    try:
        parsed = _QALLMOutput.model_validate_json(cleaned)
    except ValidationError:
        return (
            AskResponse(
                question=question,
                answer=REFUSAL_ANSWER,
                grounded=False,
                citations=[],
                latency_ms=resp.latency_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
            ),
            {
                "top_dense_score": top_dense,
                "refusal_reason": "invalid_json",
                "llm_model": resp.model,
            },
        )

    # Gate 2: Verify every cited chunk_id exists in SQLite results and deduplicate by (url, title)
    citations: list[Citation] = []
    seen_ids: set[str] = set()
    seen_targets: set[tuple[str, str]] = set()
    for cid in parsed.cited_chunk_ids:
        chunk = chunk_by_id.get(cid)
        target_key = (chunk.url, chunk.title) if chunk is not None else ("", "")
        if chunk is not None and cid not in seen_ids and target_key not in seen_targets:
            seen_ids.add(cid)
            seen_targets.add(target_key)
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    source_type=chunk.source_type,
                    title=chunk.title,
                    url=chunk.url,
                    section=chunk.section,
                    source_text=_short_quote(chunk.text),
                )
            )

    if not parsed.grounded or not citations:
        return (
            AskResponse(
                question=question,
                answer=REFUSAL_ANSWER,
                grounded=False,
                citations=[],
                latency_ms=resp.latency_ms,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
            ),
            {
                "top_dense_score": top_dense,
                "refusal_reason": "gate2_ungrounded",
                "llm_model": resp.model,
            },
        )

    return (
        AskResponse(
            question=question,
            answer=parsed.answer.strip(),
            grounded=True,
            citations=citations,
            latency_ms=resp.latency_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        ),
        {
            "top_dense_score": top_dense,
            "refusal_reason": None,
            "llm_model": resp.model,
        },
    )


def answer_question(
    question: str,
    scored_chunks: Sequence[ScoredChunk],
    llm_client: BaseLLMClient,
    *,
    min_dense_score: float = 0.32,
) -> AskResponse:
    """Answer a MintMyStory question strictly from retrieved chunks with two-gate refusal."""
    response, _ = answer_question_with_meta(
        question=question,
        scored_chunks=scored_chunks,
        llm_client=llm_client,
        min_dense_score=min_dense_score,
    )
    return response
