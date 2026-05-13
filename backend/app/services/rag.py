"""RagEngine — retrieval-augmented generation with grounding guarantees.

This is the file most worth reviewing. The four grounding guarantees from
DESIGN.md §3 live here:

  G-1 Retrieval is mandatory: if no chunk passes the score threshold, the
      LLM is **not called**; a refusal is returned.
  G-2 Citations are validated post-generation. Any `[n]` outside `1..len(hits)`
      is stripped from the answer. Only validated citations are returned in
      the response.
  G-3 The prompt explicitly forbids outside knowledge (CHAT_PROMPT_V1).
  G-4 The score threshold filters low-confidence retrieval before prompt-building.
"""

from __future__ import annotations

import logging
import re
from time import perf_counter

from app.adapters.protocols import Embedder, LLMClient, VectorStore
from app.models.schemas import ChatAnswer, Citation, Message, ScoredChunk
from app.services.prompts import CHAT_PROMPT_V1, REFUSAL_ANSWER

logger = logging.getLogger(__name__)

# Match [1], [12], etc. — bracketed positive integers only.
_CITATION_RE = re.compile(r"\[(\d+)\]")

# A short snippet of the source chunk, used in API responses.
_SNIPPET_CHARS = 240


class RagEngine:
    """Retrieve → ground → generate → validate citations."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        store: VectorStore,
        llm: LLMClient,
        k: int = 4,
        score_threshold: float = 0.35,
        history_window: int = 4,
        max_tokens: int = 512,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self._k = k
        self._score_threshold = score_threshold
        self._history_window = history_window
        self._max_tokens = max_tokens

    async def ask(
        self,
        collection: str,
        question: str,
        history: list[Message] | None = None,
    ) -> ChatAnswer:
        question = (question or "").strip()
        if not question:
            return ChatAnswer(answer=REFUSAL_ANSWER, citations=[])

        history = history or []

        # 1. Embed question.
        [qvec] = await self._embedder.embed([question])

        # 2. Retrieval with score threshold (G-4).
        hits = await self._store.search(
            collection,
            qvec,
            k=self._k,
            score_threshold=self._score_threshold,
        )

        # 3. Refusal short-circuit (G-1): no LLM call when no relevant chunks.
        if not hits:
            logger.info(
                "rag_refusal",
                extra={"collection": collection, "question_chars": len(question)},
            )
            return ChatAnswer(answer=REFUSAL_ANSWER, citations=[])

        # 4. Truncate history to last N messages.
        recent = history[-self._history_window :] if self._history_window > 0 else []

        # 5. Build the grounded prompt.
        prompt = self._build_prompt(hits, question, recent)

        # 6. Generate.
        t0 = perf_counter()
        raw_answer = await self._llm.generate(
            prompt,
            max_tokens=self._max_tokens,
            temperature=0.2,
        )
        latency_ms = int((perf_counter() - t0) * 1000)

        # 7. Validate citations (G-2).
        cleaned_answer, valid_ns = _validate_citations(raw_answer, len(hits))
        valid_set = set(valid_ns)
        # Include ALL retrieved chunks in the response, not just cited ones —
        # the source panel shows full retrieval evidence so reviewers can see
        # what was available to the model, and which subset the model chose
        # to ground its answer in. `cited=True/False` lets the UI distinguish.
        citations = [
            Citation(
                n=i + 1,
                section=hit.section,
                snippet=_snippet(hit.text),
                score=hit.score,
                cited=(i + 1) in valid_set,
            )
            for i, hit in enumerate(hits)
        ]

        # G-2 (continued): distinguish three post-LLM scenarios so the UI
        # shows the right thing:
        #
        #   A. Genuine refusal — LLM output contains the refusal sentinel
        #      ("I don't see that in the article."). Even though retrieval
        #      returned chunks, the LLM judged none of them answered the
        #      question. Show the refusal as-is; no warning.
        #
        #   B. Grounded answer — at least one valid [n] citation present.
        #      Render the answer + citations.
        #
        #   C. Ungrounded answer — factual-looking text with zero valid [n].
        #      This protects against small-model behaviour where the LLM
        #      ignores the citation rule and reasons from prior knowledge.
        #      Append a warning banner.
        is_refusal = REFUSAL_ANSWER.lower() in cleaned_answer.lower()
        any_cited = bool(valid_set)
        if not any_cited and not is_refusal:
            cleaned_answer = (
                cleaned_answer.rstrip()
                + "\n\n(⚠ This answer was not grounded in the retrieved sources — "
                "the model did not cite any of them. Treat with caution.)"
            )
        elif is_refusal and not any_cited:
            # Normalise: just return the canonical refusal sentinel cleanly.
            cleaned_answer = REFUSAL_ANSWER

        logger.info(
            "rag_answered",
            extra={
                "collection": collection,
                "k": len(hits),
                "valid_citations": len(valid_set),
                "latency_ms": latency_ms,
            },
        )

        return ChatAnswer(answer=cleaned_answer, citations=citations)

    def _build_prompt(
        self,
        hits: list[ScoredChunk],
        question: str,
        history: list[Message],
    ) -> str:
        numbered = "\n\n".join(
            f"[{i + 1}] (Section: {h.section or '(lead)'}) {h.text}"
            for i, h in enumerate(hits)
        )
        if history:
            history_block = "\n".join(
                f"{m.role}: {m.content}" for m in history
            )
        else:
            history_block = "(none)"
        return CHAT_PROMPT_V1.format(
            numbered_sources=numbered,
            history=history_block,
            question=question,
        )


def _validate_citations(answer: str, k: int) -> tuple[str, list[int]]:
    """Strip any `[n]` where `n` is outside `1..k`. Return (cleaned_answer,
    ordered_unique_valid_ns).

    Behaviour:
    - Valid `[n]` (1 ≤ n ≤ k) is preserved in the text.
    - Out-of-range `[n]` is removed from the text (no leftover bracketed
      garbage) — and the offending number is not in the citation list.
    - The returned list is sorted ascending and deduplicated, so the UI can
      render `[1] [2]` chips in stable order.
    """
    if not answer:
        return answer, []

    found_valid: set[int] = set()

    def _replace(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if 1 <= n <= k:
            found_valid.add(n)
            return m.group(0)
        # Out of range — drop the bracketed token.
        return ""

    cleaned = _CITATION_RE.sub(_replace, answer)
    # Tidy up double spaces / dangling punctuation created by stripping `[5]`.
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned, sorted(found_valid)


def _snippet(text: str, max_chars: int = _SNIPPET_CHARS) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"
