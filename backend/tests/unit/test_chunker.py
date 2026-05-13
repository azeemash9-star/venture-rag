"""Unit tests for the token-aware chunker."""

from __future__ import annotations

import pytest

from app.models.schemas import Article, Section
from app.services.chunker import Chunker


def _make_article(sections: list[tuple[str, str]]) -> Article:
    secs = [Section(heading=h, text=t) for h, t in sections]
    plain = "\n\n".join(f"{h}\n{t}" if h else t for h, t in sections)
    return Article(title="Test", url="https://en.wikipedia.org/wiki/Test",
                   sections=secs, plain_text=plain, references=[])


class TestChunker:
    def test_chunk_overlap_must_be_smaller_than_size(self):
        with pytest.raises(ValueError):
            Chunker(chunk_size=100, chunk_overlap=100)

    def test_empty_article_returns_empty_list(self):
        article = Article(title="Empty", url="https://en.wikipedia.org/wiki/Empty",
                          sections=[], plain_text="", references=[])
        assert Chunker().chunk(article) == []

    def test_short_section_produces_one_chunk(self):
        article = _make_article([("Intro", "Llama is a family of language models.")])
        chunks = Chunker(chunk_size=200, chunk_overlap=20).chunk(article)
        assert len(chunks) == 1
        assert chunks[0].section == "Intro"
        assert chunks[0].index == 0
        assert "Llama" in chunks[0].text

    def test_section_heading_preserved_across_pieces(self):
        # Long body forces multiple chunks within the same section.
        long_text = "Sentence about Llama architecture. " * 200
        article = _make_article([("Architecture", long_text)])
        chunks = Chunker(chunk_size=100, chunk_overlap=20).chunk(article)
        assert len(chunks) > 1
        assert all(c.section == "Architecture" for c in chunks)

    def test_indices_are_unique_and_sequential(self):
        article = _make_article([
            ("Architecture", "Llama uses RMSNorm. " * 80),
            ("Training", "Trained on tokens. " * 80),
            ("Releases", "Llama 1, 2, 3. " * 80),
        ])
        chunks = Chunker(chunk_size=80, chunk_overlap=10).chunk(article)
        indices = [c.index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_lead_section_label(self):
        """A section without a heading is labelled "(lead)"."""
        article = _make_article([("", "Llama is a language model family.")])
        chunks = Chunker().chunk(article)
        assert chunks[0].section == "(lead)"

    def test_whitespace_only_section_skipped(self):
        article = _make_article([
            ("Architecture", "Llama uses RMSNorm."),
            ("Empty", "   \n   \n   "),
            ("Training", "Trained on tokens."),
        ])
        chunks = Chunker().chunk(article)
        sections = {c.section for c in chunks}
        assert "Empty" not in sections
        assert "Architecture" in sections
        assert "Training" in sections

    def test_chunks_have_no_empty_text(self):
        article = _make_article([("Architecture", "Llama uses RMSNorm. " * 50)])
        chunks = Chunker(chunk_size=60, chunk_overlap=10).chunk(article)
        assert all(c.text.strip() for c in chunks)

    def test_default_chunk_size_works_on_realistic_section(self):
        """A typical Wikipedia section should produce ≥1 chunk at default 450/80 settings."""
        article = _make_article([("Architecture", "Llama uses the transformer architecture. " * 30)])
        chunks = Chunker().chunk(article)
        assert len(chunks) >= 1
        assert all(c.section == "Architecture" for c in chunks)

    def test_duplicate_chunk_text_is_deduplicated(self):
        """Regression: Wikipedia's nested sections (level-2 inside level-1) cause the
        same text to appear in both parent and child sections. The chunker must
        deduplicate so Qdrant doesn't end up with multiple identical-text chunks
        that all retrieve together and crowd the citations panel.
        """
        repeated = "Llama 1 models are only available as foundational models. " * 8
        article = _make_article([
            ("Versions", repeated),       # parent section includes child text
            ("Initial release", repeated),  # child section, same content
        ])
        chunks = Chunker(chunk_size=200, chunk_overlap=20).chunk(article)
        texts = [c.text for c in chunks]
        assert len(texts) == len(set(texts)), f"duplicate chunk texts: {texts}"
