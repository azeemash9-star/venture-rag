"""End-to-end integration test against a REAL Qdrant via testcontainers.

The brief (§3.6) explicitly requires "at least one integration test that
exercises the real wired-up stack." This test does that for Qdrant. The LLM
side is stubbed via `respx` — running a real 3B model in CI would be slow,
GPU-dependent, and non-deterministic, all of which are bad for an integration
test. The Qdrant boundary is the one most worth exercising for real: it has
its own protocol, on-disk indexes, and cosine-distance math.

What we assert end-to-end:
  1. Ingest a fixture article → real Qdrant has the chunks (count > 0).
  2. Chat against the article → retrieval works against real Qdrant; the
     stubbed LLM's `[1]` citation resolves to a real chunk with its real
     section heading.
  3. Re-ingesting the same URL is idempotent — second call hits the cache
     and doesn't re-embed.

Marked `@pytest.mark.integration` so unit-only runs can skip via `-m "not integration"`.
"""

from __future__ import annotations

import asyncio
import socket
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
import pytest
import respx
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

# testcontainers is optional at import time so unit-only runs don't need Docker.
testcontainers_qdrant = pytest.importorskip("testcontainers.qdrant")

from app.adapters.qdrant_store import QdrantStore
from app.api import chat as chat_api
from app.api import health as health_api
from app.api import ingest as ingest_api
from app.config import Settings
from app.models.schemas import Article, Section
from app.services.chunker import Chunker
from app.services.rag import RagEngine
from app.services.scraper import normalise_url
from app.services.summariser import Summariser

pytestmark = pytest.mark.integration


# ---------- Stubs reused from the unit-test conftest ------------------------


class _StubLLM:
    """Deterministic LLM stub. Returns canned text per `kind` keyword in prompt."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def generate(
        self, prompt: str, *, system=None, max_tokens=512, temperature=0.2
    ) -> str:
        self.calls.append({"prompt": prompt, "max_tokens": max_tokens})
        if "ARTICLE TITLE" in prompt:  # summariser prompt
            return "Llama is a family of language models from Meta with multiple sizes."
        # Chat prompt — emit one valid citation to prove the wiring.
        return "Llama uses RMSNorm normalisation [1]."

    async def aclose(self) -> None:
        pass


class _StubEmbedder:
    """Deterministic embeddings (hash → 8-dim vector). Matches FakeEmbedder shape."""

    DIM = 8

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += len(texts)
        return [self._vec(t) for t in texts]

    @property
    def dim(self) -> int:
        return self.DIM

    @staticmethod
    def _vec(text: str) -> list[float]:
        import hashlib
        h = hashlib.sha256(text.encode("utf-8")).digest()
        return [((h[i] / 255.0) * 2.0) - 1.0 for i in range(_StubEmbedder.DIM)]

    async def aclose(self) -> None:
        pass


class _StubScraper:
    """Returns a fixed article — doesn't hit the network."""

    def __init__(self, article: Article) -> None:
        self._article = article
        self.calls = 0

    async def fetch(self, url: str) -> Article:
        normalise_url(url)  # still validates
        self.calls += 1
        return self._article

    async def aclose(self) -> None:
        pass


def _sample_article() -> Article:
    return Article(
        title="Llama (language model)",
        url="https://en.wikipedia.org/wiki/Llama_(language_model)",
        sections=[
            Section(heading="", text="Llama is a family of language models from Meta. " * 10),
            Section(heading="Architecture", text="Llama uses RMSNorm normalisation and SwiGLU activation. " * 8),
            Section(heading="Training", text="Llama was trained on a corpus of tokens. " * 8),
        ],
        plain_text="...",
        references=[],
    )


def _docker_available() -> bool:
    """Quick check: is the Docker daemon reachable on localhost?"""
    try:
        sock = socket.create_connection(("127.0.0.1", 2375), timeout=1)
        sock.close()
        return True
    except OSError:
        # Fall back to env-driven check (Windows Docker Desktop uses a named pipe).
        import os
        return os.path.exists(r"\\.\pipe\docker_engine") or os.path.exists("/var/run/docker.sock")


@pytest.fixture(scope="module")
def qdrant_container():
    if not _docker_available():
        pytest.skip("Docker not available — skipping integration test.")
    QdrantContainer = testcontainers_qdrant.QdrantContainer
    with QdrantContainer("qdrant/qdrant:v1.11.0") as c:
        # Wait for HTTP port to be ready.
        host = c.get_container_host_ip()
        port = c.get_exposed_port(6333)
        yield host, int(port)


@asynccontextmanager
async def _build_app(*, store: QdrantStore, scraper, embedder, llm) -> AsyncIterator[FastAPI]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(health_api.router, prefix="/api")
    app.include_router(ingest_api.router, prefix="/api")
    app.include_router(chat_api.router, prefix="/api")

    app.state.settings = Settings()
    app.state.scraper = scraper
    app.state.embedder = embedder
    app.state.store = store
    app.state.llm = llm
    app.state.summariser = Summariser(llm=llm)
    app.state.chunker = Chunker(chunk_size=200, chunk_overlap=40)
    app.state.rag = RagEngine(
        embedder=embedder, store=store, llm=llm,
        k=4, score_threshold=0.0,  # threshold=0 so deterministic stubs all pass
    )
    app.state.article_metadata = {}
    app.state.ingest_locks = {}
    yield app


@pytest.mark.asyncio
async def test_end_to_end_real_qdrant(qdrant_container):
    """Full ingest → chat → idempotent re-ingest against a REAL Qdrant."""
    host, port = qdrant_container
    store = QdrantStore(host=host, port=port)
    scraper = _StubScraper(_sample_article())
    embedder = _StubEmbedder()
    llm = _StubLLM()

    try:
        async with _build_app(store=store, scraper=scraper, embedder=embedder, llm=llm) as app:
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as c:
                # 1. INGEST
                r1 = await c.post("/api/ingest", json={
                    "url": "https://en.wikipedia.org/wiki/Llama_(language_model)"
                }, timeout=30)
                assert r1.status_code == 200, r1.text
                body1 = r1.json()
                aid = body1["article_id"]
                assert body1["cached"] is False
                assert body1["chunk_count"] > 0
                assert "Llama" in body1["summary"]
                assert scraper.calls == 1
                # Embedder called once per chunk.
                first_embed_calls = embedder.calls
                assert first_embed_calls == body1["chunk_count"]

                # Verify real Qdrant collection now has points.
                assert await store.collection_has_points(aid) is True

                # 2. CHAT — exercises real retrieval
                r2 = await c.post("/api/chat", json={
                    "article_id": aid,
                    "question": "What normalisation does Llama use?",
                    "history": [],
                }, timeout=30)
                assert r2.status_code == 200, r2.text
                body2 = r2.json()
                # The stub LLM emits "[1]" — that must be preserved (valid citation).
                assert "[1]" in body2["answer"]
                # The citations array contains ALL retrieved chunks (k=4) with
                # a `cited` flag identifying which the LLM actually referenced.
                assert len(body2["citations"]) >= 1
                cited = [c for c in body2["citations"] if c["cited"]]
                assert len(cited) == 1
                assert cited[0]["n"] == 1
                # The citation must carry real chunk metadata (proves retrieval worked).
                assert cited[0]["section"]  # some non-empty section
                assert cited[0]["snippet"]  # some non-empty snippet

                # 3. IDEMPOTENT RE-INGEST — embedder must NOT do new chunk-embed work
                #    on the second ingest (the chat in step 2 added one question-embed,
                #    so we snapshot the counter NOW, before re-ingest).
                pre_reingest_embed_calls = embedder.calls
                r3 = await c.post("/api/ingest", json={
                    "url": "https://en.wikipedia.org/wiki/Llama_(language_model)"
                }, timeout=30)
                assert r3.status_code == 200, r3.text
                body3 = r3.json()
                assert body3["article_id"] == aid
                assert body3["cached"] is True
                assert embedder.calls == pre_reingest_embed_calls  # no new embed work
                assert scraper.calls == 1  # no second scrape
    finally:
        await store.aclose()
