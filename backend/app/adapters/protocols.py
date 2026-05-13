"""The three Protocols that form the spine of the architecture.

Services depend on these, never on concrete adapters. Tests substitute in-memory
fakes that satisfy these Protocols.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.models.schemas import ChunkRecord, ScoredChunk


@runtime_checkable
class LLMClient(Protocol):
    """Anything that can generate text from a prompt."""

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn texts into fixed-dimensional vectors."""

    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    @property
    def dim(self) -> int: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class VectorStore(Protocol):
    """Anything that can upsert and similarity-search vectors."""

    async def ensure_collection(self, name: str, dim: int) -> None: ...

    async def collection_has_points(self, name: str) -> bool: ...

    async def upsert(self, name: str, items: list[ChunkRecord]) -> None: ...

    async def search(
        self,
        name: str,
        vector: list[float],
        k: int,
        score_threshold: float,
    ) -> list[ScoredChunk]: ...

    async def aclose(self) -> None: ...
