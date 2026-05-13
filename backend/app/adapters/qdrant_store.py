"""Qdrant vector-store adapter — implements the `VectorStore` Protocol.

Uses `AsyncQdrantClient`. ``ensure_collection`` is idempotent: it inspects
existing collections and creates one with the requested dim only if absent.
"""

from __future__ import annotations

import logging
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as rest
from qdrant_client.http.exceptions import UnexpectedResponse

from app.models.schemas import ChunkRecord, ScoredChunk

logger = logging.getLogger(__name__)


class QdrantStore:
    """Implements `VectorStore` against a Qdrant HTTP endpoint."""

    def __init__(self, *, host: str, port: int = 6333) -> None:
        self._client = AsyncQdrantClient(host=host, port=port, prefer_grpc=False)
        self._host = host
        self._port = port

    async def aclose(self) -> None:
        await self._client.close()

    async def ensure_collection(self, name: str, dim: int) -> None:
        """Idempotent: creates the collection with cosine distance if missing."""
        try:
            existing = await self._client.get_collection(collection_name=name)
            # If it exists with a different dim that's a real problem — surface it.
            existing_dim = _vec_size(existing)
            if existing_dim is not None and existing_dim != dim:
                raise ValueError(
                    f"Collection {name} exists with dim {existing_dim}, requested {dim}"
                )
            return
        except (UnexpectedResponse, ValueError) as exc:
            # ValueError above re-raised; UnexpectedResponse from "not found" → create.
            if isinstance(exc, ValueError):
                raise
        except Exception:  # qdrant-client raises various exception types for "not found"
            pass

        await self._client.create_collection(
            collection_name=name,
            vectors_config=rest.VectorParams(size=dim, distance=rest.Distance.COSINE),
        )
        logger.info("collection_created", extra={"collection": name, "dim": dim})

    async def collection_has_points(self, name: str) -> bool:
        try:
            info = await self._client.get_collection(collection_name=name)
        except Exception:
            return False
        count = _points_count(info)
        return bool(count and count > 0)

    async def upsert(self, name: str, items: list[ChunkRecord]) -> None:
        if not items:
            return
        points = [
            rest.PointStruct(
                id=_to_point_id(it.id),
                vector=it.vector,
                payload={
                    "text": it.text,
                    "section": it.section,
                    "index": it.index,
                    "url": it.url,
                },
            )
            for it in items
        ]
        await self._client.upsert(collection_name=name, points=points, wait=True)
        logger.info("upserted_points", extra={"collection": name, "count": len(items)})

    async def search(
        self,
        name: str,
        vector: list[float],
        k: int,
        score_threshold: float,
    ) -> list[ScoredChunk]:
        results = await self._client.search(
            collection_name=name,
            query_vector=vector,
            limit=k,
            score_threshold=score_threshold,
            with_payload=True,
        )
        hits: list[ScoredChunk] = []
        for r in results:
            payload = r.payload or {}
            hits.append(ScoredChunk(
                text=str(payload.get("text", "")),
                section=str(payload.get("section", "")),
                index=int(payload.get("index", 0)),
                url=str(payload.get("url", "")),
                score=float(r.score),
            ))
        return hits


# ---------- Helpers ---------------------------------------------------------


def _to_point_id(s: str) -> int:
    """Qdrant accepts unsigned ints or UUIDs as point IDs. Hash the string ID
    into a 63-bit positive int for compactness."""
    import hashlib
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") >> 1  # 63 bits, positive


def _vec_size(info: Any) -> int | None:
    """Extract vector dimension from a `get_collection` response across client versions."""
    try:
        vc = info.config.params.vectors  # type: ignore[attr-defined]
        if hasattr(vc, "size"):
            return int(vc.size)
        if isinstance(vc, dict):
            # Named vectors: take the first one's size.
            for v in vc.values():
                if hasattr(v, "size"):
                    return int(v.size)
    except AttributeError:
        return None
    return None


def _points_count(info: Any) -> int | None:
    for attr in ("points_count", "vectors_count"):
        v = getattr(info, attr, None)
        if v is not None:
            return int(v)
    return None
