"""Ollama embedding adapter — talks to `/api/embeddings` over HTTP.

`nomic-embed-text` returns 768-dim float vectors. Batched in groups of 16 to
keep individual requests small; Ollama doesn't support multi-text batches in
the embeddings endpoint, so the "batch" is just a bounded fan-out.
"""

from __future__ import annotations

import asyncio
import logging
from time import perf_counter

import httpx

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when the embedding call fails after retries."""


class OllamaEmbedder:
    """Implements the `Embedder` Protocol against an Ollama HTTP endpoint."""

    BATCH_SIZE = 16
    _DIM_CACHE: dict[str, int] = {}

    def __init__(
        self,
        *,
        host: str,
        model: str,
        timeout_s: float = 10.0,
        max_retries: int = 1,
    ) -> None:
        self._host = host.rstrip("/")
        self._model = model
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(timeout=timeout_s)
        self._known_dim: int | None = self._DIM_CACHE.get(model)

    async def aclose(self) -> None:
        await self._client.aclose()

    @property
    def dim(self) -> int:
        if self._known_dim is None:
            # Lazy: we only know after first call. Sensible default for
            # nomic-embed-text; tests override.
            return 768
        return self._known_dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        t0 = perf_counter()
        results: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[start : start + self.BATCH_SIZE]
            vectors = await asyncio.gather(*(self._embed_one(t) for t in batch))
            results.extend(vectors)
        logger.info(
            "embedded_batch",
            extra={"count": len(texts), "latency_ms": int((perf_counter() - t0) * 1000)},
        )
        return results

    async def _embed_one(self, text: str) -> list[float]:
        last_exc: Exception | None = None
        url = f"{self._host}/api/embeddings"
        for attempt in range(self._max_retries + 1):
            try:
                r = await self._client.post(
                    url, json={"model": self._model, "prompt": text}
                )
                r.raise_for_status()
                payload = r.json()
                vec = payload.get("embedding")
                if not isinstance(vec, list) or not vec:
                    raise EmbeddingError("Ollama returned no embedding")
                if self._known_dim is None:
                    self._known_dim = len(vec)
                    self._DIM_CACHE[self._model] = self._known_dim
                return [float(x) for x in vec]
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(0.2 * (attempt + 1))
        raise EmbeddingError(f"Ollama embeddings unreachable: {last_exc}") from last_exc
