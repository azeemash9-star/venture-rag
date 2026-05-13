"""API-layer tests for /ingest, /chat, /healthz.

Builds a FastAPI app with the fakes wired into app.state directly — no real
network, no real model.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import chat as chat_api
from app.api import health as health_api
from app.api import ingest as ingest_api
from app.config import Settings
from app.models.schemas import Article, Section
from app.services.article_id import article_id_for
from app.services.rag import RagEngine
from app.services.scraper import ArticleFetchError, EmptyArticle, normalise_url
from app.services.summariser import Summariser


def _build_app(*, scraper, embedder, store, llm, summariser=None, rag=None,
               settings: Settings | None = None) -> FastAPI:
    """Build a FastAPI app with all dependencies pre-injected via app.state."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(health_api.router, prefix="/api")
    app.include_router(ingest_api.router, prefix="/api")
    app.include_router(chat_api.router, prefix="/api")

    app.state.settings = settings or Settings()
    app.state.scraper = scraper
    app.state.embedder = embedder
    app.state.store = store
    app.state.llm = llm
    app.state.summariser = summariser or Summariser(llm=llm)
    app.state.rag = rag or RagEngine(embedder=embedder, store=store, llm=llm)
    app.state.article_metadata = {}
    app.state.ingest_locks = {}
    return app


# ---------- Stub scraper ----------------------------------------------------


class StubScraper:
    def __init__(self, article: Article | None = None, *, exc: Exception | None = None):
        self._article = article
        self._exc = exc
        self.calls: list[str] = []

    async def fetch(self, url: str) -> Article:
        self.calls.append(url)
        # Normalise still raises InvalidWikipediaURL — we mimic by passing through.
        normalise_url(url)
        if self._exc:
            raise self._exc
        assert self._article is not None
        return self._article

    async def aclose(self) -> None:  # pragma: no cover
        pass


def _sample_article() -> Article:
    return Article(
        title="Llama (language model)",
        url="https://en.wikipedia.org/wiki/Llama_(language_model)",
        sections=[
            Section(heading="", text="Llama is a family of language models from Meta. " * 5),
            Section(heading="Architecture", text="Llama uses RMSNorm and SwiGLU. " * 10),
            Section(heading="Training", text="Trained on a corpus of tokens. " * 10),
        ],
        plain_text="...",
        references=[],
    )


# ---------- /healthz --------------------------------------------------------


@pytest.mark.asyncio
async def test_healthz_reports_ok_when_deps_up(fake_embedder, fake_store, fake_llm):
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)

    async with respx.mock() as mock:
        mock.get("http://host.docker.internal:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": []})
        )
        mock.get("http://qdrant:6333/").mock(
            return_value=httpx.Response(200)
        )
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            r = await c.get("/api/healthz")

    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["ollama"] == "ok"
    assert body["qdrant"] == "ok"


@pytest.mark.asyncio
async def test_healthz_reports_degraded_when_ollama_down(fake_embedder, fake_store, fake_llm):
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)

    async with respx.mock() as mock:
        mock.get("http://host.docker.internal:11434/api/tags").mock(
            side_effect=httpx.ConnectError("down")
        )
        mock.get("http://qdrant:6333/").mock(return_value=httpx.Response(200))
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            r = await c.get("/api/healthz")

    body = r.json()
    assert body["status"] == "degraded"
    assert body["ollama"] == "down"


# ---------- /ingest ---------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_invalid_url_returns_422(fake_embedder, fake_store, fake_llm):
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/ingest", json={"url": "https://example.com/foo"})
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_ingest_happy_path_returns_summary_and_chunks(fake_embedder, fake_store, fake_llm):
    fake_llm._default = "Llama is a family of language models from Meta. It supports many sizes."
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/ingest", json={
            "url": "https://en.wikipedia.org/wiki/Llama_(language_model)"
        })

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["article_id"].startswith("article_")
    assert body["title"] == "Llama (language model)"
    assert "Llama" in body["summary"]
    assert body["chunk_count"] > 0
    assert body["cached"] is False


@pytest.mark.asyncio
async def test_ingest_is_idempotent_on_second_call(fake_embedder, fake_store, fake_llm):
    fake_llm._default = "Summary text."
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r1 = await c.post("/api/ingest", json={
            "url": "https://en.wikipedia.org/wiki/Llama_(language_model)"
        })
        r2 = await c.post("/api/ingest", json={
            "url": "https://en.wikipedia.org/wiki/Llama_(language_model)"
        })

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["article_id"] == r2.json()["article_id"]
    assert r2.json()["cached"] is True
    # Scraper called only once — the second call short-circuited.
    assert len(scraper.calls) == 1


@pytest.mark.asyncio
async def test_concurrent_ingest_of_same_url_serialises(
    fake_embedder, fake_store, fake_llm
):
    """Regression: two simultaneous POSTs for the same URL must not both
    scrape+embed (which produced double-upserted chunks before the per-article
    asyncio.Lock was added). The second request waits, then sees the cache."""
    import asyncio
    fake_llm._default = "Summary text."
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)

    url = "https://en.wikipedia.org/wiki/Llama_(language_model)"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r1, r2 = await asyncio.gather(
            c.post("/api/ingest", json={"url": url}),
            c.post("/api/ingest", json={"url": url}),
        )

    assert r1.status_code == 200 and r2.status_code == 200
    # Scraper called exactly once across both requests.
    assert len(scraper.calls) == 1
    # Exactly one ingest hit Qdrant; the other returned cached.
    cached_flags = sorted([r1.json()["cached"], r2.json()["cached"]])
    assert cached_flags == [False, True]


@pytest.mark.asyncio
async def test_ingest_url_normalisation_collapses_mobile_to_desktop(
    fake_embedder, fake_store, fake_llm
):
    """Mobile and desktop URLs for the same article must produce the same article_id."""
    fake_llm._default = "Summary."
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r1 = await c.post("/api/ingest", json={
            "url": "https://en.wikipedia.org/wiki/Llama_(language_model)"
        })
        r2 = await c.post("/api/ingest", json={
            "url": "https://en.m.wikipedia.org/wiki/Llama_(language_model)#History"
        })

    assert r1.json()["article_id"] == r2.json()["article_id"]


@pytest.mark.asyncio
async def test_ingest_404_returns_422(fake_embedder, fake_store, fake_llm):
    scraper = StubScraper(None, exc=EmptyArticle("missing"))
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/ingest", json={
            "url": "https://en.wikipedia.org/wiki/Nonexistent"
        })
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_ingest_upstream_failure_returns_502(fake_embedder, fake_store, fake_llm):
    scraper = StubScraper(None, exc=ArticleFetchError("dead"))
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/ingest", json={
            "url": "https://en.wikipedia.org/wiki/X"
        })
    assert r.status_code == 502


@pytest.mark.asyncio
async def test_ingest_qdrant_unavailable_returns_503(fake_embedder, fake_llm):
    scraper = StubScraper(_sample_article())
    broken_store = AsyncMock()
    broken_store.collection_has_points = AsyncMock(side_effect=RuntimeError("qdrant down"))
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=broken_store, llm=fake_llm)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/ingest", json={
            "url": "https://en.wikipedia.org/wiki/Llama_(language_model)"
        })
    assert r.status_code == 503


# ---------- /chat -----------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_unknown_article_returns_404(fake_embedder, fake_store, fake_llm):
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/chat", json={
            "article_id": "article_unknown",
            "question": "What?",
            "history": [],
        })
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_chat_happy_path_after_ingest(fake_embedder, fake_store, fake_llm):
    fake_llm._default = "Llama uses RMSNorm [1]."
    scraper = StubScraper(_sample_article())
    app = _build_app(scraper=scraper, embedder=fake_embedder, store=fake_store, llm=fake_llm)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        ingest_resp = await c.post("/api/ingest", json={
            "url": "https://en.wikipedia.org/wiki/Llama_(language_model)"
        })
        article_id = ingest_resp.json()["article_id"]

        chat_resp = await c.post("/api/chat", json={
            "article_id": article_id,
            "question": "What normalisation does Llama use?",
            "history": [],
        })

    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "answer" in body
    assert isinstance(body["citations"], list)


@pytest.mark.asyncio
async def test_chat_refusal_when_no_hits(fake_embedder, fake_llm):
    """If the store has the collection but returns no hits, refusal is returned."""
    # Use a store that ALWAYS returns empty hits.
    store = AsyncMock()
    store.collection_has_points = AsyncMock(return_value=True)
    store.search = AsyncMock(return_value=[])

    app = _build_app(scraper=StubScraper(_sample_article()),
                     embedder=fake_embedder, store=store, llm=fake_llm)
    # Pre-populate so /chat doesn't 404.
    aid = article_id_for("https://en.wikipedia.org/wiki/X")
    app.state.article_metadata[aid] = {"title": "X", "summary": "...", "url": "u", "chunk_count": 0}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/chat", json={
            "article_id": aid,
            "question": "What is the capital of France?",
            "history": [],
        })

    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "I don't see that in the article."
    assert body["citations"] == []
    assert len(fake_llm.calls) == 0  # critical: LLM not called on refusal
