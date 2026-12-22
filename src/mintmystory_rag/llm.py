from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)
RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)


DEFAULT_RETRY_BACKOFFS: tuple[float, ...] = (0.0, 10.0, 20.0, 40.0, 60.0)


def _post_with_retry(
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    provider_label: str,
    backoffs: tuple[float, ...] = DEFAULT_RETRY_BACKOFFS,
) -> tuple[dict[str, Any], float]:
    """POST JSON with exponential backoff on transient 429/5xx responses."""
    last_exc: Exception | None = None
    for idx, wait in enumerate(backoffs):
        if wait > 0:
            logger.warning("%s rate-limited; retrying in %.1fs...", provider_label, wait)
            time.sleep(wait)
        start = time.perf_counter()
        is_last = idx == len(backoffs) - 1
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, json=payload, headers=headers)
                if response.status_code in RETRYABLE_STATUS_CODES and not is_last:
                    last_exc = httpx.HTTPStatusError(
                        f"HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                    continue
                response.raise_for_status()
                latency_ms = (time.perf_counter() - start) * 1000.0
                return response.json(), latency_ms
        except httpx.HTTPError as exc:
            last_exc = exc
            if is_last:
                raise LLMClientError(f"{provider_label} request failed: {exc}") from exc
    raise LLMClientError(f"{provider_label} request failed: {last_exc}")


class LLMClientError(RuntimeError):
    """Raised when an LLM provider request fails or returns an empty response."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM response including token usage and latency for later evals."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class BaseLLMClient(ABC):
    """Thin provider-agnostic LLM interface used by extraction, generation, and judging."""

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> LLMResponse:
        """Execute a single chat/text completion and return normalized text and usage."""


class GeminiLLMClient(BaseLLMClient):
    """Direct REST client for Google Gemini generateContent API."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout: float = 60.0,
        backoffs: tuple[float, ...] = DEFAULT_RETRY_BACKOFFS,
    ) -> None:
        if not api_key:
            raise ValueError("GeminiLLMClient requires a non-empty api_key")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.backoffs = backoffs

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> LLMResponse:
        url = f"{self.BASE_URL}/models/{self.model}:generateContent"
        generation_config: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
        if seed is not None:
            generation_config["seed"] = seed

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        data, latency_ms = _post_with_retry(
            url,
            payload=payload,
            headers=headers,
            timeout=self.timeout,
            provider_label="Gemini",
            backoffs=self.backoffs,
        )

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMClientError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise LLMClientError(f"Gemini returned empty text: {data}")

        usage = data.get("usageMetadata") or {}
        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
            latency_ms=latency_ms,
        )


class OpenAICompatibleLLMClient(BaseLLMClient):
    """REST client for OpenAI-compatible chat APIs (OpenAI, Mistral, Together, Groq, Ollama)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        backoffs: tuple[float, ...] = DEFAULT_RETRY_BACKOFFS,
    ) -> None:
        if not api_key:
            raise ValueError("OpenAICompatibleLLMClient requires a non-empty api_key")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.backoffs = backoffs

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if seed is not None:
            payload["seed"] = seed

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        data, latency_ms = _post_with_retry(
            url,
            payload=payload,
            headers=headers,
            timeout=self.timeout,
            provider_label="OpenAI-compatible",
            backoffs=self.backoffs,
        )

        choices = data.get("choices") or []
        if not choices:
            raise LLMClientError(f"Provider returned no choices: {data}")
        text = (choices[0].get("message", {}).get("content") or "").strip()
        if not text:
            raise LLMClientError(f"Provider returned empty message content: {data}")

        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency_ms,
        )


class FallbackLLMClient(BaseLLMClient):
    """Wraps a primary LLM client and fails over to a secondary provider on LLMClientError."""

    def __init__(self, primary: BaseLLMClient, fallback: BaseLLMClient) -> None:
        self.primary = primary
        self.fallback = fallback

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        seed: int | None = None,
    ) -> LLMResponse:
        try:
            return self.primary.complete(
                system_prompt,
                user_prompt,
                temperature=temperature,
                json_mode=json_mode,
                seed=seed,
            )
        except LLMClientError as exc:
            logger.warning("Primary LLM failed (%s); failing over to fallback LLM.", exc)
            return self.fallback.complete(
                system_prompt,
                user_prompt,
                temperature=temperature,
                json_mode=json_mode,
                seed=seed,
            )


def create_llm_client(
    provider: str,
    model: str,
    api_key: str,
    base_url: str = "",
    *,
    timeout: float = 60.0,
    backoffs: tuple[float, ...] = DEFAULT_RETRY_BACKOFFS,
) -> BaseLLMClient:
    """Factory that builds a concrete LLM client from provider settings."""
    if provider == "gemini":
        return GeminiLLMClient(api_key=api_key, model=model, timeout=timeout, backoffs=backoffs)
    if provider == "openai_compatible":
        resolved_base = base_url or "https://api.openai.com/v1"
        return OpenAICompatibleLLMClient(
            api_key=api_key,
            model=model,
            base_url=resolved_base,
            timeout=timeout,
            backoffs=backoffs,
        )
    raise ValueError(f"Unsupported LLM provider: {provider!r}")
