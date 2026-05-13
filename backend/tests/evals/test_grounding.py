"""RAG grounding evals — deterministic pipeline tests with a stub LLM.

These are framed as *evals* rather than unit tests because they're verifying
end-to-end RAG correctness — but they're deliberately deterministic. A full
LLM-as-judge eval against a real model would be flaky on a 3B model, expensive,
and out of scope (see DESIGN.md §2 "Tradeoffs — Considered & Rejected").

What we DO test here:
  - Refusal pipeline (no retrieval → no LLM call → exact refusal string).
  - Valid citations are preserved end-to-end.
  - Hallucinated citations are stripped — the single most important grounding
    guarantee in the system.

What we DON'T test here:
  - LLM answer quality.
  - Whether the model phrases things well.
  - Retrieval recall against ground-truth labelled examples.

If those become important in the future, we'd add `tests/evals/quality/` with
a separate, optional pytest marker — see NOTES.md "with another two days."
"""

from __future__ import annotations

import pytest

from app.models.schemas import ScoredChunk
from app.services.prompts import REFUSAL_ANSWER
from app.services.rag import RagEngine


def _hits(n: int) -> list[ScoredChunk]:
    return [
        ScoredChunk(
            text=f"Fact about Llama section {i + 1}.",
            section=f"Section{i + 1}",
            index=i,
            url="https://en.wikipedia.org/wiki/Llama",
            score=0.7 - 0.05 * i,
        )
        for i in range(n)
    ]


@pytest.mark.asyncio
async def test_eval_case_1_valid_citations_preserved(fake_embedder, fake_store, fake_llm):
    """Eval case 1: stub LLM emits valid [1] [2] — both must survive end-to-end."""
    fake_store.set_search_results(_hits(3))
    fake_llm._default = "Llama uses RMSNorm [1] and was trained on tokens [2]."

    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)
    answer = await rag.ask("article_llama", "Tell me about Llama.", history=[])

    assert "[1]" in answer.answer
    assert "[2]" in answer.answer
    # All retrieved chunks (k=3) are returned for the source panel; only the
    # ones the LLM actually cited are flagged `cited=True`.
    citation_ns = [c.n for c in answer.citations]
    assert citation_ns == [1, 2, 3]
    cited_ns = [c.n for c in answer.citations if c.cited]
    assert cited_ns == [1, 2]
    # Citations carry their source section and snippet.
    assert all(c.section.startswith("Section") for c in answer.citations)
    assert all(c.snippet for c in answer.citations)


@pytest.mark.asyncio
async def test_eval_case_2_hallucinated_citation_stripped(
    fake_embedder, fake_store, fake_llm
):
    """Eval case 2: stub LLM emits [5] when only 3 chunks were retrieved.
    The grounding validator must strip [5] from text and not return it."""
    fake_store.set_search_results(_hits(3))
    fake_llm._default = "Llama is a model [1]. It uses RMSNorm [2]. It also does [5]."

    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)
    answer = await rag.ask("article_llama", "How does Llama work?", history=[])

    assert "[5]" not in answer.answer, "Hallucinated citation must be removed from text"
    citation_ns = [c.n for c in answer.citations]
    assert 5 not in citation_ns, "Hallucinated citation must not be returned"
    # All k=3 retrieved chunks present; cited subset is [1, 2] (5 was stripped).
    assert citation_ns == [1, 2, 3]
    cited_ns = [c.n for c in answer.citations if c.cited]
    assert cited_ns == [1, 2]


@pytest.mark.asyncio
async def test_eval_case_3_empty_retrieval_triggers_refusal(
    fake_embedder, fake_store, fake_llm
):
    """Eval case 3: retrieval returns nothing → refusal returned WITHOUT
    calling the LLM. This is the strongest grounding guarantee — when the
    article has no relevant content, the system cannot hallucinate because
    the LLM is bypassed entirely."""
    fake_store.set_search_results([])
    fake_llm._default = "This should never be returned."

    rag = RagEngine(embedder=fake_embedder, store=fake_store, llm=fake_llm)
    answer = await rag.ask(
        "article_llama",
        "What is the capital of France?",
        history=[],
    )

    assert answer.answer == REFUSAL_ANSWER
    assert answer.citations == []
    assert len(fake_llm.calls) == 0, "LLM must not be called when retrieval is empty"
