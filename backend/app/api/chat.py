"""POST /api/chat — grounded RAG with citation validation."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from app.models.schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    state = request.app.state
    article_id = req.article_id

    if article_id not in state.article_metadata:
        # Allow chat over a known collection even if metadata is lost (after restart):
        # check Qdrant directly.
        try:
            has_points = await state.store.collection_has_points(article_id)
        except Exception as exc:
            logger.warning("qdrant_unreachable", extra={"err": str(exc)})
            raise HTTPException(status_code=503, detail="Vector store unavailable") from exc
        if not has_points:
            raise HTTPException(status_code=404, detail="Unknown article_id")

    try:
        answer = await state.rag.ask(article_id, req.question, history=req.history)
    except Exception as exc:
        logger.warning("rag_failed", extra={"err": str(exc)})
        raise HTTPException(status_code=503, detail="Local LLM unavailable") from exc

    return ChatResponse(answer=answer.answer, citations=answer.citations)
