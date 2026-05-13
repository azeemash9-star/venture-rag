"""Health probe — reports liveness and dependency status."""

from __future__ import annotations

import logging
from typing import Literal

import httpx
from fastapi import APIRouter, Request
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ollama: Literal["ok", "down"]
    qdrant: Literal["ok", "down"]


@router.get("/healthz", response_model=HealthResponse)
async def healthz(request: Request) -> HealthResponse:
    """Liveness + dependency check.

    Used by the docker-compose healthcheck and by the frontend to decide
    whether to show a degraded-state banner.
    """
    settings = request.app.state.settings
    ollama_ok = await _check_ollama(settings.ollama_host)
    qdrant_ok = await _check_qdrant(settings.qdrant_host, settings.qdrant_port)
    overall = "ok" if (ollama_ok and qdrant_ok) else "degraded"
    return HealthResponse(
        status=overall,
        ollama="ok" if ollama_ok else "down",
        qdrant="ok" if qdrant_ok else "down",
    )


async def _check_ollama(host: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(f"{host}/api/tags")
            return r.status_code == 200
    except (httpx.HTTPError, OSError):
        return False


async def _check_qdrant(host: str, port: int) -> bool:
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(f"http://{host}:{port}/")
            return r.status_code == 200
    except (httpx.HTTPError, OSError):
        return False
