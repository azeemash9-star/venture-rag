"""Ollama chat LLM adapter — implements the `LLMClient` Protocol.

Uses `/api/generate` (non-streaming, single full response). 2 retries with
linear backoff to absorb the occasional cold-load hiccup when the model
hasn't been touched recently.
"""

from __future__ import annotations

import asyncio
import logging
from time import perf_counter

import httpx

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when the LLM call fails after retries."""


class OllamaLLMClient:
    """Implements `LLMClient` against an Ollama HTTP endpoint."""

    def __init__(
        self,
        *,
        host: str,
        model: str,
        timeout_s: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self._host = host.rstrip("/")
        self._model = model
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(timeout=timeout_s)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        url = f"{self._host}/api/generate"
        body: dict[str, object] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        if system:
            body["system"] = system

        t0 = perf_counter()
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                r = await self._client.post(url, json=body)
                r.raise_for_status()
                payload = r.json()
                response = payload.get("response")
                if not isinstance(response, str) or not response.strip():
                    raise LLMError("Ollama returned empty response")
                logger.info(
                    "llm_call",
                    extra={
                        "model": self._model,
                        "prompt_chars": len(prompt),
                        "latency_ms": int((perf_counter() - t0) * 1000),
                        "attempt": attempt + 1,
                    },
                )
                return response.strip()
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    # Linear backoff: 200ms, 800ms.
                    await asyncio.sleep(0.2 if attempt == 0 else 0.8)
        raise LLMError(f"Ollama unreachable: {last_exc}") from last_exc
