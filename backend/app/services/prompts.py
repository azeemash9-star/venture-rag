"""Prompt constants. Versioned by suffix (`_V1`) so a future refactor that
weakens the prompt is visible in diffs and caught by `test_prompts.py`."""

from __future__ import annotations

# ---------- Summary prompt --------------------------------------------------

SUMMARY_PROMPT_V1 = """You are a concise technical writer. Given the structural content of a Wikipedia article below (lead paragraph, section headings, and the first sentence of each section), write a 4-6 sentence summary that:

- States what the subject is in the first sentence.
- Captures the 3-5 most important aspects covered by the article.
- Uses neutral, encyclopaedic tone.
- Does not invent facts not present in the input.

ARTICLE TITLE: {title}

CONTENT:
{structural_content}

Summary:"""


# ---------- Chat prompt -----------------------------------------------------

CHAT_PROMPT_V1 = """You answer questions about a specific Wikipedia article using ONLY the numbered sources provided below. Follow these rules without exception:

1. EVERY factual claim in your answer MUST cite its source with a bracketed token like [1] or [2] pointing to the numbered source it came from. An answer with no [n] citations is wrong.
2. Use ONLY information present in the numbered sources. Do not use outside knowledge. Do not speculate.
3. If the sources do not contain the answer, reply with exactly this single sentence and nothing else: "I don't see that in the article."
4. Be concise. 1-4 sentences unless the question demands more.

EXAMPLE (showing the required citation style):

SOURCES:
[1] (Section: History) Python was created by Guido van Rossum and first released in 1991.
[2] (Section: Design) Python emphasises code readability and uses significant indentation.

QUESTION: Who created Python and when?

Answer: Python was created by Guido van Rossum and first released in 1991 [1].

---

Now answer the user's question below using the same citation style.

SOURCES:
{numbered_sources}

CONVERSATION HISTORY (most recent first, may be empty):
{history}

QUESTION: {question}

Answer:"""


# ---------- Refusal sentinel -----------------------------------------------

REFUSAL_ANSWER = "I don't see that in the article."
