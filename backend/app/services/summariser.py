"""Article summariser.

Feeds the LLM the *structural* content of the article (lead paragraph +
section headings + first sentence of each section), not the entire body.
This:
  - Keeps the prompt comfortably under llama3.2:3b's effective context.
  - Gives the model what it needs (topology, not every detail).
  - Is faster and cheaper.
"""

from __future__ import annotations

import logging
import re
from time import perf_counter

from app.adapters.protocols import LLMClient
from app.models.schemas import Article
from app.services.prompts import SUMMARY_PROMPT_V1

logger = logging.getLogger(__name__)

_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


class Summariser:
    # Default tuned for CPU inference on llama3.2:3b: keep both the prompt
    # and the generation small so the request finishes well under the
    # nginx proxy timeout. Override via `summary_max_tokens` env var.
    def __init__(self, *, llm: LLMClient, max_tokens: int = 250) -> None:
        self._llm = llm
        self._max_tokens = max_tokens

    async def summarise(self, article: Article) -> str:
        structural = self._extract_structural(article)
        prompt = SUMMARY_PROMPT_V1.format(
            title=article.title,
            structural_content=structural,
        )
        t0 = perf_counter()
        out = await self._llm.generate(
            prompt,
            max_tokens=self._max_tokens,
            temperature=0.3,
        )
        logger.info(
            "article_summarised",
            extra={
                "title": article.title,
                "input_chars": len(structural),
                "output_chars": len(out),
                "latency_ms": int((perf_counter() - t0) * 1000),
            },
        )
        return out.strip()

    @staticmethod
    def _extract_structural(article: Article) -> str:
        """Lead paragraph (if present) + each section heading + that section's
        first sentence. Capped at ~3 KB (~750 tokens) to bound LLM input."""
        parts: list[str] = []
        for section in article.sections:
            heading = section.heading.strip()
            first_sentence = _first_sentence(section.text)
            if heading:
                parts.append(f"## {heading}\n{first_sentence}")
            else:
                # Lead — keep the full first paragraph, not just one sentence.
                lead_para = section.text.split("\n\n", 1)[0].strip()
                parts.append(lead_para)
        joined = "\n\n".join(parts)
        # 3000-char cap (~750 tokens) — small enough for CPU summarisation
        # in <90s on llama3.2:3b; large enough to capture article topology.
        return joined[:3000]


def _first_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    parts = _SENTENCE_END_RE.split(text, maxsplit=1)
    return parts[0].strip()
