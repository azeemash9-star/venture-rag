"""Shared fixtures: in-memory fakes for the three Protocols + sample data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.adapters.protocols import Embedder, LLMClient, VectorStore
from app.models.schemas import ChunkRecord, ScoredChunk


FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def mediawiki_response() -> dict[str, Any]:
    """Canonical MediaWiki `action=parse` response used by scraper tests."""
    return json.loads((FIXTURES_DIR / "mediawiki_parse_response.json").read_text(encoding="utf-8"))


# ---------- Fake LLM --------------------------------------------------------


class FakeLLM:
    """In-memory LLM. Records every call; returns canned responses by queue or rule."""

    def __init__(self, response: str | list[str] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        if isinstance(response, list):
            self._queue: list[str] = list(response)
            self._default: str | None = None
        else:
            self._queue = []
            self._default = response

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": temperature,
        })
        if self._queue:
            return self._queue.pop(0)
        if self._default is not None:
            return self._default
        return "stub answer"

    async def aclose(self) -> None:  # pragma: no cover - trivial
        pass


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


# ---------- Fake Embedder ---------------------------------------------------


class FakeEmbedder:
    """Deterministic embeddings derived from text hash. 8-dim for test speed."""

    DIM = 8

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vec(t) for t in texts]

    @property
    def dim(self) -> int:
        return self.DIM

    @staticmethod
    def _vec(text: str) -> list[float]:
        # Simple deterministic projection: hash → 8 floats in [-1, 1].
        import hashlib
        h = hashlib.sha256(text.encode("utf-8")).digest()
        return [((h[i] / 255.0) * 2.0) - 1.0 for i in range(FakeEmbedder.DIM)]

    async def aclose(self) -> None:  # pragma: no cover - trivial
        pass


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


# ---------- Fake VectorStore ------------------------------------------------


class FakeVectorStore:
    """In-memory vector store. Cosine similarity; supports k + threshold."""

    def __init__(self) -> None:
        self.collections: dict[str, list[ChunkRecord]] = {}
        self.preset_hits: dict[str, list[ScoredChunk]] | None = None

    def set_search_results(self, results: list[ScoredChunk]) -> None:
        """Make `search` return these results regardless of the query vector."""
        self.preset_hits = {"_any": results}

    async def ensure_collection(self, name: str, dim: int) -> None:
        self.collections.setdefault(name, [])

    async def collection_has_points(self, name: str) -> bool:
        return bool(self.collections.get(name))

    async def upsert(self, name: str, items: list[ChunkRecord]) -> None:
        self.collections.setdefault(name, []).extend(items)

    async def search(
        self,
        name: str,
        vector: list[float],
        k: int,
        score_threshold: float,
    ) -> list[ScoredChunk]:
        if self.preset_hits is not None:
            return [h for h in self.preset_hits["_any"] if h.score >= score_threshold][:k]
        items = self.collections.get(name, [])
        scored = [
            ScoredChunk(
                text=it.text,
                section=it.section,
                index=it.index,
                url=it.url,
                score=_cosine(vector, it.vector),
            )
            for it in items
        ]
        scored.sort(key=lambda s: s.score, reverse=True)
        return [s for s in scored if s.score >= score_threshold][:k]

    async def aclose(self) -> None:  # pragma: no cover - trivial
        pass


def _cosine(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


@pytest.fixture
def fake_store() -> FakeVectorStore:
    return FakeVectorStore()


# ---------- Protocol structural-check fixture -------------------------------


@pytest.fixture
def assert_protocols():
    """A helper for tests that want to assert the fakes still satisfy the Protocols."""
    def _check(llm: object, emb: object, store: object) -> None:
        assert isinstance(llm, LLMClient)
        assert isinstance(emb, Embedder)
        assert isinstance(store, VectorStore)
    return _check
