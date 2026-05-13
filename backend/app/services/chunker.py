"""Token-aware chunking via langchain-text-splitters + tiktoken (cl100k_base).

Each section is chunked independently so chunk metadata (`section`) is preserved
and reviewers can see which part of the article a citation came from.
"""

from __future__ import annotations

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.models.schemas import Article, Chunk

logger = logging.getLogger(__name__)


class Chunker:
    """Chunks an Article into ~`chunk_size` token pieces with `overlap` overlap.

    Uses `RecursiveCharacterTextSplitter.from_tiktoken_encoder` so the
    splitter counts tokens, not characters. `cl100k_base` is the OpenAI
    tokenizer; close-enough proxy for Llama tokenisation per DESIGN.md §6.
    """

    def __init__(self, *, chunk_size: int = 450, chunk_overlap: int = 80) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, article: Article) -> list[Chunk]:
        """Split each section independently; preserve section heading + ordinal index.

        Deduplicates by chunk text — Wikipedia's nested section structure (level-2
        inside level-1) means parent sections include their children's text, so the
        same content can appear in multiple sections. We keep the first occurrence
        (preserves the most specific section heading because children come after
        their parents in the MediaWiki sections list).
        """
        if not article.sections:
            return []

        results: list[Chunk] = []
        seen_texts: set[str] = set()
        running_index = 0
        for section in article.sections:
            if not section.text.strip():
                continue
            pieces = self._splitter.split_text(section.text)
            for piece in pieces:
                piece = piece.strip()
                if not piece:
                    continue
                # Dedupe by exact text. Avoids the parent-includes-child duplication
                # that nested Wikipedia sections produce.
                if piece in seen_texts:
                    continue
                seen_texts.add(piece)
                results.append(Chunk(
                    text=piece,
                    section=section.heading or "(lead)",
                    index=running_index,
                ))
                running_index += 1

        logger.info(
            "article_chunked",
            extra={
                "url": article.url,
                "chunks": len(results),
                "chunk_size_tokens": self._chunk_size,
                "chunk_overlap_tokens": self._chunk_overlap,
            },
        )
        return results
