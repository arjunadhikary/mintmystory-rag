"""Optional Langfuse OTLP/HTTP tracing hook (zero extra SDK dependency, no-op when unconfigured)."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx

from mintmystory_rag.schemas import QueryLogEntry

logger = logging.getLogger(__name__)


def _attr(key: str, value: Any) -> dict[str, Any]:
    """Encode one OpenTelemetry KeyValue attribute in OTLP/HTTP JSON format."""
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


def _to_unix_nanos(iso_ts: str) -> int:
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
    except ValueError:
        dt = datetime.now(UTC)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1_000_000_000)


def emit_langfuse_trace(
    entry: QueryLogEntry,
    *,
    public_key: str,
    secret_key: str,
    host: str = "https://cloud.langfuse.com",
    timeout: float = 3.0,
    transport: httpx.BaseTransport | None = None,
) -> bool:
    """Send a single RAG generation span to Langfuse's native OTLP/HTTP endpoint.

    Returns True when Langfuse accepts the span, False when unconfigured or on network error.
    Never raises so tracing cannot degrade user-facing /ask requests.
    """
    if not public_key or not secret_key:
        return False

    auth_raw = f"{public_key}:{secret_key}".encode()
    auth_header = "Basic " + base64.b64encode(auth_raw).decode("ascii")
    url = f"{host.rstrip('/')}/api/public/otel/v1/traces"

    trace_hex = hashlib.md5(entry.trace_id.encode("utf-8")).hexdigest()
    span_hex = uuid.uuid4().hex[:16]
    end_ns = _to_unix_nanos(entry.created_at)
    duration_ns = max(1, int(entry.latency_ms * 1_000_000))
    start_ns = end_ns - duration_ns

    attributes: list[dict[str, Any]] = [
        _attr("langfuse.trace.name", "mintmystory_rag.ask"),
        _attr("langfuse.trace.input", entry.question),
        _attr("langfuse.trace.output", entry.answer_preview),
        _attr("langfuse.observation.type", "generation"),
        _attr("langfuse.observation.input", entry.question),
        _attr("langfuse.observation.output", entry.answer_preview),
        _attr("gen_ai.request.model", entry.llm_model or "none"),
        _attr("gen_ai.usage.input_tokens", entry.prompt_tokens),
        _attr("gen_ai.usage.output_tokens", entry.completion_tokens),
        _attr("langfuse.observation.metadata.trace_id", entry.trace_id),
        _attr("langfuse.observation.metadata.mode", entry.mode),
        _attr("langfuse.observation.metadata.cache_hit", entry.cache_hit),
        _attr("langfuse.observation.metadata.grounded", entry.grounded),
        _attr("langfuse.observation.metadata.cited_chunk_ids", json.dumps(entry.cited_chunk_ids)),
    ]
    if entry.top_dense_score is not None:
        attributes.append(
            _attr("langfuse.observation.metadata.top_dense_score", entry.top_dense_score)
        )
    if entry.refusal_reason:
        attributes.append(
            _attr("langfuse.observation.metadata.refusal_reason", entry.refusal_reason)
        )

    payload: dict[str, Any] = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        _attr("service.name", "mintmystory-rag"),
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "mintmystory_rag.tracing", "version": "1.0.0"},
                        "spans": [
                            {
                                "traceId": trace_hex,
                                "spanId": span_hex,
                                "name": "mintmystory_rag.ask",
                                "kind": 1,
                                "startTimeUnixNano": str(start_ns),
                                "endTimeUnixNano": str(end_ns),
                                "attributes": attributes,
                                "status": {"code": 1},
                            }
                        ],
                    }
                ],
            }
        ]
    }

    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            resp = client.post(
                url,
                json=payload,
                headers={
                    "Authorization": auth_header,
                    "Content-Type": "application/json",
                    "x-langfuse-ingestion-version": "4",
                },
            )
            resp.raise_for_status()
        return True
    except httpx.HTTPError as exc:
        logger.warning("Langfuse OTLP trace emission failed (non-fatal): %s", exc)
        return False
