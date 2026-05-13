"""FastAPI entrypoint — lifespan-wired dependencies, no CORS (nginx proxies /api/*)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from app.api import chat, health, ingest
from app.config import get_settings
from app.logging_config import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Wire up shared clients once per process; tear down on shutdown."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("startup", extra={"chat_model": settings.chat_model, "embed_model": settings.embed_model})

    # Lazy adapter wiring — concrete adapters constructed here, services injected
    # with their Protocol-typed dependencies. Tests bypass this by setting
    # `app.state.*` directly.
    from app.adapters.ollama_embed import OllamaEmbedder
    from app.adapters.ollama_llm import OllamaLLMClient
    from app.adapters.qdrant_store import QdrantStore
    from app.services.rag import RagEngine
    from app.services.scraper import WikipediaScraper
    from app.services.summariser import Summariser

    embedder = OllamaEmbedder(host=settings.ollama_host, model=settings.embed_model,
                              timeout_s=settings.embed_timeout_s)
    llm = OllamaLLMClient(host=settings.ollama_host, model=settings.chat_model,
                          timeout_s=settings.ollama_timeout_s,
                          max_retries=settings.ollama_retries)
    store = QdrantStore(host=settings.qdrant_host, port=settings.qdrant_port)
    scraper = WikipediaScraper(timeout_s=settings.wiki_timeout_s,
                               max_retries=settings.wiki_retries)
    summariser = Summariser(llm=llm, max_tokens=settings.summary_max_tokens)
    rag = RagEngine(embedder=embedder, store=store, llm=llm,
                    k=settings.retrieval_k,
                    score_threshold=settings.retrieval_score_threshold,
                    history_window=settings.history_window,
                    max_tokens=settings.chat_max_tokens)

    app.state.settings = settings
    app.state.scraper = scraper
    app.state.embedder = embedder
    app.state.store = store
    app.state.llm = llm
    app.state.summariser = summariser
    app.state.rag = rag
    app.state.article_metadata = {}  # article_id -> {title, summary, url}
    app.state.ingest_locks = {}  # article_id -> asyncio.Lock — serialises concurrent ingests

    try:
        yield
    finally:
        await embedder.aclose()
        await llm.aclose()
        await store.aclose()
        await scraper.aclose()
        logger.info("shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Venture RAG",
        description="Containerised RAG chat over a Wikipedia article.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(health.router, prefix="/api")
    app.include_router(ingest.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    return app


app = create_app()
