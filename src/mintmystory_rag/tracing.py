"""Optional Langfuse HTTP tracing hook (zero extra SDK dependency, no-op when unconfigured)."""

from __future__ import annotations

import base64
import logging
import uuid
from typing import Any

import httpx

from mintmystory_rag.schemas import QueryLogEntry

logger = logging.getLogger(__name__)


def emit_langfuse_trace(
    entry: QueryLogEntry,
    *,
    public_key: str,
    secret_key: str,
    host: str = "https://cloud.langfuse.com",
    timeout: float = 3.0,
    transport: httpx.BaseTransport | None = None,
) -> bool:
    """Send a single RAG trace + generation observation to Langfuse's ingestion API.

    Returns True when Langfuse accepts the batch, False when unconfigured or on network error.
    Never raises so tracing cannot degrade user-facing /ask requests.
    """
    if not public_key or not secret_key:
        return False

    auth_raw = f"{public_key}:{secret_key}".encode()
    auth_header = "Basic " + base64.b64encode(auth_raw).decode("ascii")
    url = f"{host.rstrip('/')}/api/public/ingestion"

    metadata: dict[str, Any] = {
        "mode": entry.mode,
        "cache_hit": entry.cache_hit,
        "top_dense_score": entry.top_dense_score,
        "grounded": entry.grounded,
        "refusal_reason": entry.refusal_reason,
        "cited_chunk_ids": entry.cited_chunk_ids,
        "latency_ms": entry.latency_ms,
    }
    batch: list[dict[str, Any]] = [
        {
            "id": f"evt_{uuid.uuid4().hex[:12]}",
            "type": "trace-create",
            "timestamp": entry.created_at,
            "body": {
                "id": entry.trace_id,
                "name": "mintmystory_rag.ask",
                "input": {"question": entry.question},
                "output": {"answer": entry.answer_preview, "grounded": entry.grounded},
                "metadata": metadata,
                "tags": [
                    entry.mode,
                    "cache_hit" if entry.cache_hit else "cache_miss",
                    "grounded" if entry.grounded else "refused",
                ],
            },
        },
        {
            "id": f"evt_{uuid.uuid4().hex[:12]}",
            "type": "generation-create",
            "timestamp": entry.created_at,
            "body": {
                "id": f"gen_{uuid.uuid4().hex[:12]}",
                "traceId": entry.trace_id,
                "name": "rag_answer",
                "model": entry.llm_model or "none",
                "input": entry.question,
                "output": entry.answer_preview,
                "usage": {
                    "input": entry.prompt_tokens,
                    "output": entry.completion_tokens,
                    "total": entry.prompt_tokens + entry.completion_tokens,
                },
                "metadata": metadata,
            },
        },
    ]

    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.post(
                url,
                json={"batch": batch},
                headers={"Authorization": auth_header, "Content-Type": "application/json"},
            )
            resp.raise_for_status()
        return True
    except httpx.HTTPError as exc:
        logger.warning("Langfuse trace emission failed (non-fatal): %s", exc)
        return False
