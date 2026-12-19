"""Model-agnostic client (Gemini / Ollama / Mock) with bounded 429/503 exponential backoff."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

import httpx

from app.config import ProviderConfigError, Settings


class ProviderRateLimitError(RuntimeError):
    """Raised when an upstream LLM provider stays rate-limited after max retries."""


class ProviderCallError(RuntimeError):
    """Raised on unrecoverable upstream provider failures or malformed responses."""


_TRANSIENT_503_PATTERN = re.compile(
    r"\b503\b|service unavailable|temporarily unavailable|overloaded",
    flags=re.IGNORECASE,
)


def _is_transient_call_error(exc: ProviderCallError) -> bool:
    """Return True when a ProviderCallError represents a transient 503/overload state."""
    return bool(_TRANSIENT_503_PATTERN.search(str(exc)))


_GENERATOR_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "required": ["generator_cot", "candidates"],
    "properties": {
        "generator_cot": {"type": "STRING"},
        "candidates": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": [
                    "id",
                    "title",
                    "category",
                    "summary",
                    "assumptions",
                    "trade_offs",
                    "first_experiment",
                ],
                "properties": {
                    "id": {"type": "STRING"},
                    "title": {"type": "STRING"},
                    "category": {
                        "type": "STRING",
                        "enum": [
                            "conventional",
                            "low_cost",
                            "automated",
                            "unconventional",
                        ],
                    },
                    "summary": {"type": "STRING"},
                    "assumptions": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "trade_offs": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "first_experiment": {"type": "STRING"},
                },
            },
        },
    },
}


@dataclass(frozen=True)
class LLMRequest:
    """Normalized request passed to any LLM backend."""

    role: str
    system_prompt: str
    user_prompt: str
    response_format: str = "json"
    max_tokens: int = 2048
    temperature: float = 0.2
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by any LLM backend."""

    text: str
    provider: str
    model: str
    cost_usd: Decimal = Decimal("0.00")
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1


class LLMBackend(Protocol):
    """Protocol implemented by mock, Gemini, and Ollama backends."""

    async def complete(self, request: LLMRequest) -> LLMResponse: ...


class MockLLMBackend:
    """Deterministic zero-cost backend for Phase 1 local development and tests."""

    def __init__(
        self,
        handler: Callable[[LLMRequest], LLMResponse] | None = None,
        *,
        simulated_cost_usd: Decimal = Decimal("0.00"),
    ) -> None:
        self._handler = handler
        self._simulated_cost_usd = simulated_cost_usd
        self.calls: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if self._handler is not None:
            return self._handler(request)
        return LLMResponse(
            text=json.dumps({"role": request.role, "ok": True}),
            provider="mock",
            model="mock-deterministic-v1",
            cost_usd=self._simulated_cost_usd,
        )


def _retry_delay_seconds(
    attempt_index: int,
    base_delay_sec: float,
    max_delay_sec: float,
    retry_after_header: str | None,
) -> float:
    if retry_after_header:
        try:
            parsed = float(retry_after_header.strip())
            if parsed >= 0:
                return min(parsed, max_delay_sec)
        except ValueError:
            pass
    return min(base_delay_sec * (2**attempt_index), max_delay_sec)


def _extract_gemini_text(data: dict[str, Any]) -> str:
    """Extract concatenated non-thought text parts from a Gemini generateContent payload."""
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderCallError(
            "Upstream provider returned an unexpected response shape."
        ) from exc

    if not isinstance(parts, list) or not parts:
        raise ProviderCallError("Upstream provider returned empty content parts.")

    text_chunks = [
        str(part["text"])
        for part in parts
        if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str)
    ]
    if not text_chunks:
        text_chunks = [
            str(part["text"])
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
    if not text_chunks:
        raise ProviderCallError("Upstream provider returned no text payload.")
    return "".join(text_chunks)


class GeminiHTTPBackend:
    """Lightweight Gemini REST backend using httpx (x-goog-api-key header, no URL leaks)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_sec: float = 30.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ProviderConfigError("LLM provider is not configured for requests right now.")
        self._api_key = api_key
        self._model = model
        self._timeout_sec = timeout_sec
        self._http_client = http_client

    async def complete(self, request: LLMRequest) -> LLMResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        max_output_tokens = (
            max(request.max_tokens, 8192)
            if request.role == "generator"
            else max(request.max_tokens, 4096)
        )
        generation_config: dict[str, Any] = {
            "temperature": request.temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if request.response_format == "json":
            generation_config["responseMimeType"] = "application/json"
            if request.role == "generator":
                generation_config["responseSchema"] = _GENERATOR_RESPONSE_SCHEMA

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": request.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": request.user_prompt}]}],
            "generationConfig": generation_config,
        }

        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=self._timeout_sec)
        try:
            response = await client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise ProviderCallError(
                f"Upstream provider request failed: {type(exc).__name__}"
            ) from exc
        finally:
            if owns_client:
                await client.aclose()

        if response.status_code in (429, 503):
            retry_after = response.headers.get("Retry-After")
            err = ProviderRateLimitError(
                f"Upstream provider transiently unavailable (HTTP {response.status_code})."
            )
            err.retry_after = retry_after  # type: ignore[attr-defined]
            raise err
        if response.status_code >= 400:
            raise ProviderCallError(f"Upstream provider returned HTTP {response.status_code}.")

        data = response.json()
        text = _extract_gemini_text(data)

        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0) or 0)
        out_tok = int(usage.get("candidatesTokenCount", 0) or 0)
        return LLMResponse(
            text=text,
            provider="gemini",
            model=self._model,
            cost_usd=Decimal("0.00"),
            input_tokens=in_tok,
            output_tokens=out_tok,
        )


class OllamaHTTPBackend:
    """Local Ollama REST backend using httpx (8GB RAM friendly small models)."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_sec: float = 60.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_sec = timeout_sec
        self._http_client = http_client

    async def complete(self, request: LLMRequest) -> LLMResponse:
        url = f"{self._base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self._model,
            "stream": False,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "options": {
                "temperature": request.temperature,
                "num_ctx": 4096,
            },
        }
        if request.response_format == "json":
            payload["format"] = "json"

        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=self._timeout_sec)
        try:
            response = await client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise ProviderCallError(
                f"Local model request failed: {type(exc).__name__}"
            ) from exc
        finally:
            if owns_client:
                await client.aclose()

        if response.status_code in (429, 503):
            retry_after = response.headers.get("Retry-After")
            err = ProviderRateLimitError(
                f"Local model endpoint transiently unavailable (HTTP {response.status_code})."
            )
            err.retry_after = retry_after  # type: ignore[attr-defined]
            raise err
        if response.status_code >= 400:
            raise ProviderCallError(f"Local model endpoint returned HTTP {response.status_code}.")

        data = response.json()
        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderCallError(
                "Local model endpoint returned an unexpected response shape."
            ) from exc

        return LLMResponse(
            text=text,
            provider="ollama",
            model=self._model,
            cost_usd=Decimal("0.00"),
            input_tokens=int(data.get("prompt_eval_count", 0) or 0),
            output_tokens=int(data.get("eval_count", 0) or 0),
        )


class LLMRouter:
    """Routes calls to the configured backend with bounded 429/503 exponential backoff."""

    def __init__(
        self,
        settings: Settings,
        *,
        backend: LLMBackend | None = None,
        max_429_retries: int = 3,
        base_backoff_sec: float = 0.5,
        max_backoff_sec: float = 8.0,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.max_429_retries = max_429_retries
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._backend = backend
        self.recorded_backoffs: list[float] = []

    def _resolve_backend(self) -> LLMBackend:
        if self._backend is not None:
            return self._backend
        self.settings.assert_provider_ready()
        if self.settings.llm_provider == "mock":
            self._backend = MockLLMBackend()
        elif self.settings.llm_provider == "gemini":
            gemini_model = getattr(self.settings, "gemini_model", None) or "gemini-2.5-flash"
            self._backend = GeminiHTTPBackend(
                api_key=self.settings.gemini_api_key.get_secret_value(),
                model=gemini_model,
            )
        elif self.settings.llm_provider == "ollama":
            self._backend = OllamaHTTPBackend(
                base_url=self.settings.ollama_base_url,
                model=self.settings.ollama_model,
            )
        else:
            raise ProviderConfigError("Unsupported LLM provider configured.")
        return self._backend

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute LLM completion with bounded exponential backoff on HTTP 429/503."""
        backend = self._resolve_backend()
        total_attempts = self.max_429_retries + 1

        for attempt in range(total_attempts):
            try:
                response = await backend.complete(request)
                return LLMResponse(
                    text=response.text,
                    provider=response.provider,
                    model=response.model,
                    cost_usd=response.cost_usd,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    attempts=attempt + 1,
                )
            except ProviderRateLimitError as exc:
                if attempt >= self.max_429_retries:
                    raise ProviderRateLimitError(
                        f"Transient provider errors persisted after {self.max_429_retries} retries."
                    ) from exc
                retry_after = getattr(exc, "retry_after", None)
                delay = _retry_delay_seconds(
                    attempt,
                    self.base_backoff_sec,
                    self.max_backoff_sec,
                    retry_after,
                )
                self.recorded_backoffs.append(delay)
                await_result = self._sleep_fn(delay)
                if asyncio.iscoroutine(await_result):
                    await await_result
            except ProviderCallError as exc:
                if attempt >= self.max_429_retries or not _is_transient_call_error(exc):
                    raise
                delay = _retry_delay_seconds(
                    attempt,
                    self.base_backoff_sec,
                    self.max_backoff_sec,
                    None,
                )
                self.recorded_backoffs.append(delay)
                await_result = self._sleep_fn(delay)
                if asyncio.iscoroutine(await_result):
                    await await_result

        raise ProviderCallError("Exhausted completion loop unexpectedly.")