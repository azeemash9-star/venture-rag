"""Unit tests for the Summariser service."""

from __future__ import annotations

import pytest

from app.models.schemas import Article, Section
from app.services.summariser import Summariser


def _article(sections: list[tuple[str, str]], title: str = "Llama") -> Article:
    secs = [Section(heading=h, text=t) for h, t in sections]
    plain = "\n\n".join(t for _, t in sections)
    return Article(
        title=title, url="https://en.wikipedia.org/wiki/Llama",
        sections=secs, plain_text=plain, references=[],
    )


@pytest.mark.asyncio
async def test_summarise_returns_llm_output(fake_llm):
    fake_llm._default = "Llama is a family of language models from Meta."
    summariser = Summariser(llm=fake_llm)
    summary = await summariser.summarise(_article([
        ("", "Llama is a language model family."),
        ("Architecture", "Transformer based with RMSNorm. Many sub-improvements."),
    ]))
    assert summary == "Llama is a family of language models from Meta."
    assert len(fake_llm.calls) == 1


@pytest.mark.asyncio
async def test_prompt_includes_title_and_section_headings(fake_llm):
    fake_llm._default = "Summary."
    summariser = Summariser(llm=fake_llm)
    await summariser.summarise(_article([
        ("", "Llama is a language model family."),
        ("Architecture", "Transformer based."),
        ("Training", "Trained on tokens."),
    ], title="Llama (language model)"))

    sent = fake_llm.calls[0]["prompt"]
    assert "Llama (language model)" in sent
    assert "## Architecture" in sent
    assert "## Training" in sent


@pytest.mark.asyncio
async def test_only_first_sentence_of_each_section_used(fake_llm):
    fake_llm._default = "ok"
    summariser = Summariser(llm=fake_llm)
    await summariser.summarise(_article([
        ("", "Lead paragraph."),
        ("Architecture", "Llama uses RMSNorm. Llama also uses SwiGLU. Many more details."),
    ]))
    sent = fake_llm.calls[0]["prompt"]
    assert "Llama uses RMSNorm." in sent
    # Second sentence onwards must be excluded.
    assert "SwiGLU" not in sent
    assert "Many more details" not in sent


@pytest.mark.asyncio
async def test_prompt_capped_at_6kb(fake_llm):
    fake_llm._default = "ok"
    summariser = Summariser(llm=fake_llm)
    # Sections with very long single-sentence bodies — should still cap.
    sections = [(f"Section{i}", "x" * 500 + ".") for i in range(40)]
    await summariser.summarise(_article(sections))
    sent = fake_llm.calls[0]["prompt"]
    # The *structural content* is capped at 6000 chars. The whole prompt
    # is larger because of the template; what matters is bounded growth.
    assert len(sent) < 7000


@pytest.mark.asyncio
async def test_temperature_is_low_for_factual_summary(fake_llm):
    fake_llm._default = "ok"
    summariser = Summariser(llm=fake_llm)
    await summariser.summarise(_article([("", "Llama is X.")]))
    assert fake_llm.calls[0]["temperature"] <= 0.4
