"""Pydantic schemas shared across the API layer and the service layer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------- Article / scraping ----------------------------------------------

class Section(BaseModel):
    """A logical section of a Wikipedia article."""
    heading: str
    text: str


class Article(BaseModel):
    """The structured output of the scraper."""
    title: str
    url: str
    sections: list[Section]
    plain_text: str
    references: list[str] = Field(default_factory=list)


# ---------- Chunking --------------------------------------------------------

class Chunk(BaseModel):
    """One chunk of an article, with provenance metadata."""
    text: str
    section: str
    index: int  # ordinal within the article


class ChunkRecord(BaseModel):
    """A chunk + its embedding, ready for vector-store upsert."""
    id: str
    text: str
    section: str
    index: int
    url: str
    vector: list[float]


class ScoredChunk(BaseModel):
    """A chunk returned from vector search with its similarity score."""
    text: str
    section: str
    index: int
    url: str
    score: float


# ---------- Chat ------------------------------------------------------------

Role = Literal["user", "assistant"]


class Message(BaseModel):
    role: Role
    content: str


class Citation(BaseModel):
    n: int  # 1-indexed, matches the [n] token in the answer
    section: str
    snippet: str
    score: float
    cited: bool = True  # True if the answer actually references [n]; False = retrieved but unused


class ChatAnswer(BaseModel):
    answer: str
    citations: list[Citation]


# ---------- API requests / responses ----------------------------------------

class IngestRequest(BaseModel):
    url: str


class IngestResponse(BaseModel):
    article_id: str
    title: str
    summary: str
    chunk_count: int
    cached: bool = False


class ChatRequest(BaseModel):
    article_id: str
    question: str
    history: list[Message] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
