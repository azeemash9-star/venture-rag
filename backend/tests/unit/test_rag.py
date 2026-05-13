"""Unit tests for RagEngine — the heart of the application.

These tests assert the four grounding guarantees from DESIGN.md §3:
  G-1 Refusal short-circuit — LLM never called when retrieval is empty.
  G-2 Citation validation — invalid [n] is stripped.
  G-3 Prompt contains required guardrail phrases (also covered in test_prompts).
  G-4 Score threshold passed through to the vector store.
"""

from __future__ import annotations

import pytest

from app.models.schemas import Citation, Message, ScoredChunk
from app.services.prompts import REFUSAL_ANSWER
from app.services.rag import RagEngine, _validate_citations


# ---------- Citation validation (pure function) -----------------------------


class TestCitationValidator:
    def test_valid_citations_kept(self):
        cleaned, ns = _validate_citations("Llama uses RMSNorm [1] and SwiGLU [2].", k=4)
        assert cleaned == "Llama uses RMSNorm [1] and SwiGLU [2]."
        assert ns == [1, 2]

    def test_out_of_range_citation_stripped(self):
        """The single most important test in the build.

        LLM emits `[5]` when only 4 chunks were retrieved. The validator must
        strip the `[5]` from the text and not return it as a citation.
        """
        cleaned, ns = _validate_citations("RMSNorm [1], SwiGLU [2], rotary [5].", k=4)
        assert "[5]" not in cleaned
        assert ns == [1, 2]

    def test_zero_index_stripped(self):
        cleaned, ns = _validate_citations("Sees [0] which is invalid.", k=4)
        assert "[0]" not in cleaned
        assert ns == []

    def test_negative_like_garbage_passes_through_untouched(self):
        # `[-1]` does not match `\[\d+\]` so is not stripped — it's not a citation.
        cleaned, ns = _validate_citations("Strange [-1] artefact.", k=4)
        assert cleaned == "Strange [-1] artefact."
        assert ns == []

    def test_duplicate_citations_deduplicated(self):
        cleaned, ns = _validate_citations("A [1] B [1] C [2].", k=4)
        assert ns == [1, 2]

    def test_citations_sorted(self):
        cleaned, ns = _validate_citations("A [3] B [1] C [2].", k=4)
        assert ns == [1, 2, 3]

    def test_no_citations_returns_empty_list(self):
        cleaned, ns = _validate_citations("Pure answer with no brackets.", k=4)
        assert ns == []
        assert cleaned == "Pure answer with no brackets."

    def test_empty_input(self):
        cleaned, ns = _validate_citations("", k=4)
        assert cleaned == ""
        assert ns == []

    def test_whitespace_tidied_after_strip(self):
        # When [5] is stripped, dangling spaces / punctuation should be cleaned.
        cleaned, _ = _validate_citations("A fact [5] . More.", k=4)
        assert "  " not in cleaned
        assert " ." not in cleaned

    def test_garbage_citations_like_abc_left_alone(self):
        # Non-numeric brackets are not citations.
        cleaned, ns = _validate_citations("See [abc] and [1].", k=4)
        assert "[abc]" in cleaned
        assert ns == [1]


# ---------- Refusal short-circuit (G-1) -------------------------------------


@pytest.mark.asyncio
async def test_refusal_when_no_hits_does_not_call_llm(fake_embedder, fake_store, fake_llm):
    fake_store.set_search_results([])  # nothing retrieved
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)
    answer = await rag.ask("article_x", "anything?", history=[])
    assert answer.answer == REFUSAL_ANSWER
    assert answer.citations == []
    assert len(fake_llm.calls) == 0  # critical invariant


@pytest.mark.asyncio
async def test_refusal_when_all_below_threshold(fake_embedder, fake_store, fake_llm):
    """If hits exist but the threshold filters them all, refusal triggers."""
    fake_store.set_search_results([
        ScoredChunk(text="x", section="s", index=0, url="u", score=0.2),
        ScoredChunk(text="y", section="s", index=1, url="u", score=0.1),
    ])
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm, score_threshold=0.35)
    answer = await rag.ask("article_x", "q?", history=[])
    assert answer.answer == REFUSAL_ANSWER
    assert len(fake_llm.calls) == 0


@pytest.mark.asyncio
async def test_empty_question_short_circuits(fake_embedder, fake_store, fake_llm):
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)
    answer = await rag.ask("article_x", "   ", history=[])
    assert answer.answer == REFUSAL_ANSWER
    assert len(fake_llm.calls) == 0


# ---------- Grounded answer happy path --------------------------------------


def _hits(n: int) -> list[ScoredChunk]:
    return [
        ScoredChunk(
            text=f"Fact {i + 1} about Llama.",
            section=f"Section{i + 1}",
            index=i,
            url="https://en.wikipedia.org/wiki/Llama",
            score=0.7 - 0.05 * i,
        )
        for i in range(n)
    ]


@pytest.mark.asyncio
async def test_happy_path_calls_llm_with_grounded_prompt(fake_embedder, fake_store, fake_llm):
    fake_store.set_search_results(_hits(3))
    fake_llm._default = "Llama uses [1] and was trained on [2]."
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)

    answer = await rag.ask("article_x", "Tell me about Llama.", history=[])

    assert len(fake_llm.calls) == 1
    prompt = fake_llm.calls[0]["prompt"]
    # Prompt must include all retrieved chunks, numbered.
    assert "[1] (Section: Section1)" in prompt
    assert "[2] (Section: Section2)" in prompt
    assert "[3] (Section: Section3)" in prompt
    # Question is included.
    assert "Tell me about Llama." in prompt

    # Response now contains ALL retrieved chunks (k=3) with `cited` flags so
    # the UI can show full retrieval evidence + which subset the model used.
    assert [c.n for c in answer.citations] == [1, 2, 3]
    assert [c.cited for c in answer.citations] == [True, True, False]
    assert answer.citations[0].section == "Section1"


@pytest.mark.asyncio
async def test_hallucinated_citation_is_stripped(fake_embedder, fake_store, fake_llm):
    """The most important integration of G-2: model emits [5] when k=3."""
    fake_store.set_search_results(_hits(3))
    fake_llm._default = "Llama is great [1] and [5] is a fact."
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)

    answer = await rag.ask("article_x", "Q?", history=[])
    assert "[5]" not in answer.answer
    # All retrieved chunks present in response; only [1] is marked cited.
    assert [c.n for c in answer.citations] == [1, 2, 3]
    cited_ns = [c.n for c in answer.citations if c.cited]
    assert cited_ns == [1]


# ---------- History truncation -----------------------------------------------


@pytest.mark.asyncio
async def test_history_truncated_to_window(fake_embedder, fake_store, fake_llm):
    fake_store.set_search_results(_hits(1))
    fake_llm._default = "ok [1]"
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm, history_window=4)

    history = [Message(role="user", content=f"msg-{i}") for i in range(10)]
    await rag.ask("article_x", "now", history=history)

    prompt = fake_llm.calls[0]["prompt"]
    # Only the last 4 messages must appear.
    for i in range(6, 10):
        assert f"msg-{i}" in prompt
    for i in range(0, 6):
        assert f"msg-{i}" not in prompt


@pytest.mark.asyncio
async def test_history_block_says_none_when_empty(fake_embedder, fake_store, fake_llm):
    fake_store.set_search_results(_hits(1))
    fake_llm._default = "ok [1]"
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)
    await rag.ask("article_x", "q?", history=[])
    assert "(none)" in fake_llm.calls[0]["prompt"]


# ---------- Score threshold (G-4) -------------------------------------------


@pytest.mark.asyncio
async def test_score_threshold_passed_to_store(fake_embedder, fake_store, fake_llm):
    """The vector store must be asked to filter at the configured threshold,
    not at a permissive default."""
    fake_store.set_search_results(_hits(2))
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm,
                    k=4, score_threshold=0.42)
    fake_llm._default = "x [1]"

    # Patch search to capture args.
    calls = []
    original_search = fake_store.search

    async def capture_search(name, vector, k, score_threshold):
        calls.append({"name": name, "k": k, "score_threshold": score_threshold})
        return await original_search(name, vector, k, score_threshold)

    fake_store.search = capture_search  # type: ignore[assignment]
    await rag.ask("article_x", "q?", history=[])

    assert calls[0]["k"] == 4
    assert calls[0]["score_threshold"] == 0.42


# ---------- Citation metadata correctness -----------------------------------


@pytest.mark.asyncio
async def test_citation_carries_section_and_score(fake_embedder, fake_store, fake_llm):
    fake_store.set_search_results(_hits(2))
    fake_llm._default = "X [2]."
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)
    answer = await rag.ask("article_x", "q?", history=[])

    # All k=2 retrieved chunks returned; only chunk 2 is `cited=True`.
    assert len(answer.citations) == 2
    cited = [c for c in answer.citations if c.cited]
    assert len(cited) == 1
    c = cited[0]
    assert c.n == 2
    assert c.section == "Section2"
    assert c.score == pytest.approx(0.65)
    assert "Fact 2" in c.snippet


@pytest.mark.asyncio
async def test_long_snippet_is_truncated(fake_embedder, fake_store, fake_llm):
    long_text = "a " * 300  # 600 chars
    fake_store.set_search_results([
        ScoredChunk(text=long_text, section="s", index=0, url="u", score=0.9),
    ])
    fake_llm._default = "X [1]."
    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)
    answer = await rag.ask("article_x", "q?", history=[])

    assert len(answer.citations) == 1
    assert len(answer.citations[0].snippet) <= 241  # _SNIPPET_CHARS + ellipsis
    assert answer.citations[0].snippet.endswith("…")
