"""POST /api/ingest — scrape, chunk, embed, upsert, summarise. Idempotent."""

from __future__ import annotations

import asyncio
import logging
import uuid

from fastapi import APIRouter, HTTPException, Request

from app.models.schemas import ChunkRecord, IngestRequest, IngestResponse
from app.services.article_id import article_id_for
from app.services.chunker import Chunker
from app.services.scraper import (
    ArticleFetchError,
    EmptyArticle,
    InvalidWikipediaURL,
    normalise_url,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _lock_for(state, article_id: str) -> asyncio.Lock:
    """Per-article lock so two concurrent ingests for the same URL serialise.

    Without this, a slow first ingest + an impatient retry from the user (or
    browser) can race past the idempotency check and double-upsert chunks.
    """
    locks: dict[str, asyncio.Lock] = state.ingest_locks
    lock = locks.get(article_id)
    if lock is None:
        lock = asyncio.Lock()
        locks[article_id] = lock
    return lock


@router.post("/ingest", response_model=IngestResponse)
async def ingest(req: IngestRequest, request: Request) -> IngestResponse:
    state = request.app.state

    # 1. Validate + normalise URL.
    try:
        canonical_url, _, _ = normalise_url(req.url)
    except InvalidWikipediaURL as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    article_id = article_id_for(canonical_url)

    # Acquire the per-article lock for the rest of the flow. Any concurrent
    # request for the same URL waits here, then hits the idempotency check
    # below and returns the cached result without re-doing the work.
    async with _lock_for(state, article_id):
        return await _ingest_locked(state, canonical_url, article_id)


async def _ingest_locked(state, canonical_url: str, article_id: str) -> IngestResponse:
    # 2. Idempotency check (DESIGN.md §4.1): if the collection already has
    #    points and we have metadata cached, return immediately.
    try:
        already_indexed = await state.store.collection_has_points(article_id)
    except Exception as exc:
        logger.warning("qdrant_unreachable", extra={"err": str(exc)})
        raise HTTPException(status_code=503, detail="Vector store unavailable") from exc

    if already_indexed and article_id in state.article_metadata:
        cached = state.article_metadata[article_id]
        logger.info("ingest_cached", extra={"article_id": article_id})
        return IngestResponse(
            article_id=article_id,
            title=cached["title"],
            summary=cached["summary"],
            chunk_count=cached.get("chunk_count", 0),
            cached=True,
        )

    # 3. Scrape via MediaWiki API.
    try:
        article = await state.scraper.fetch(canonical_url)
    except InvalidWikipediaURL as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except EmptyArticle as exc:
        raise HTTPException(status_code=422, detail="Article has no readable content") from exc
    except ArticleFetchError as exc:
        raise HTTPException(status_code=502, detail="Could not fetch article") from exc

    # 4. Chunk.
    chunker: Chunker = getattr(state, "chunker", None) or Chunker()
    chunks = chunker.chunk(article)
    if not chunks:
        raise HTTPException(status_code=422, detail="Article has no readable content")

    # 5. Embed.
    try:
        vectors = await state.embedder.embed([c.text for c in chunks])
    except Exception as exc:
        logger.warning("embed_failed", extra={"err": str(exc)})
        raise HTTPException(status_code=503, detail="Local LLM unavailable") from exc

    # 6. Upsert into Qdrant.
    try:
        await state.store.ensure_collection(article_id, dim=len(vectors[0]))
        records = [
            ChunkRecord(
                id=str(uuid.uuid4()),
                text=c.text, section=c.section, index=c.index,
                url=article.url, vector=vec,
            )
            for c, vec in zip(chunks, vectors)
        ]
        await state.store.upsert(article_id, records)
    except Exception as exc:
        logger.warning("upsert_failed", extra={"err": str(exc)})
        raise HTTPException(status_code=503, detail="Vector store unavailable") from exc

    # 7. Summarise.
    try:
        summary = await state.summariser.summarise(article)
    except Exception as exc:
        logger.warning("summarise_failed", extra={"err": str(exc)})
        raise HTTPException(status_code=503, detail="Local LLM unavailable") from exc

    # 8. Cache metadata and return.
    state.article_metadata[article_id] = {
        "title": article.title,
        "summary": summary,
        "url": article.url,
        "chunk_count": len(chunks),
    }
    logger.info(
        "ingest_complete",
        extra={"article_id": article_id, "title": article.title, "chunks": len(chunks)},
    )
    return IngestResponse(
        article_id=article_id,
        title=article.title,
        summary=summary,
        chunk_count=len(chunks),
        cached=False,
    )
