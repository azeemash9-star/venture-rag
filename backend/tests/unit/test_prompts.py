"""Guardrail tests for the prompt constants.

These tests are deliberately checking *text content*, not behaviour. They exist
so a refactor that accidentally weakens the prompts (e.g. removes "ONLY" or
"do not use outside knowledge") is caught immediately in CI. The grounding
contract is enforced at multiple layers (validator, refusal short-circuit,
score threshold) — but the prompt is the *first* layer, and worth defending.
"""

from __future__ import annotations

import pytest

from app.services.prompts import CHAT_PROMPT_V1, REFUSAL_ANSWER, SUMMARY_PROMPT_V1


class TestChatPromptGuardrails:
    def test_uses_word_only(self):
        assert "ONLY" in CHAT_PROMPT_V1

    def test_instructs_citation_format(self):
        assert "Cite" in CHAT_PROMPT_V1 or "cite" in CHAT_PROMPT_V1
        assert "[1]" in CHAT_PROMPT_V1

    def test_forbids_outside_knowledge(self):
        assert "do not use outside knowledge" in CHAT_PROMPT_V1.lower()

    def test_has_refusal_string(self):
        assert REFUSAL_ANSWER in CHAT_PROMPT_V1

    def test_placeholders_present(self):
        # The RagEngine will format these — missing one would 500 at runtime.
        for placeholder in ("{numbered_sources}", "{history}", "{question}"):
            assert placeholder in CHAT_PROMPT_V1


class TestSummaryPromptGuardrails:
    def test_instructs_neutrality(self):
        assert "neutral" in SUMMARY_PROMPT_V1.lower()

    def test_forbids_invention(self):
        assert "not invent" in SUMMARY_PROMPT_V1.lower() or "does not invent" in SUMMARY_PROMPT_V1.lower()

    def test_placeholders_present(self):
        for placeholder in ("{title}", "{structural_content}"):
            assert placeholder in SUMMARY_PROMPT_V1


def test_refusal_answer_is_stable_string():
    # The frontend may key on this exact string for the refusal UI state.
    assert REFUSAL_ANSWER == "I don't see that in the article."
