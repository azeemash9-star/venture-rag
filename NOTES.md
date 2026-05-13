# NOTES — AI mistakes corrected, observations, and 2-more-days backlog

This file is a **running scratchpad** kept from day 1 of the build. The brief asks for
"what your AI agent got wrong that you had to correct" — generic confessions ("AI
sometimes hallucinates") are not credible, so the entries below are specific to *this*
build.

## What the AI got wrong (corrected during execution)

_(Entries added as they happen; format: one-line description of mistake → fix.)_

- **Scraper only stripped `<sup class="reference">`, missed `<span class="reference">`.**
  MediaWiki HTML wraps inline citation markers in *both* tag types depending on
  the article. The first `test_fetch_strips_reference_markers` test caught it
  on the very first pytest run: `[1]` remained in `article.plain_text` from a
  `<span class="reference">` in the lead paragraph. Fix: extended `handle_starttag`
  / `handle_endtag` to treat `{"sup", "span"}` with `class="reference"` identically.
  This collision is exactly why the test exists — `[1]` in chunk text would have
  been indistinguishable from our own citation tokens downstream.

- **Integration test asserted embedder unchanged across re-ingest, ignoring that
  the chat step in between had also embedded the question.** Snapshotted the
  counter immediately before re-ingest instead of comparing to pre-chat. This
  is a small thing but exactly the kind of subtle off-by-one you only catch by
  actually running the test, not by reading it. Caught on first integration run.

- **Scraper's flat `_skip_depth` counter didn't balance across mixed span classes.**
  After fixing the reference-marker bug above, the second test run failed
  `test_fetch_happy_path` — the HTML parser was dropping the `<span class="mw-headline">`
  text inside `<h2>` because the matching `</span>` was decrementing `_skip_depth`
  even when the opening `<span>` had been a *passthrough* (no skip pushed). The
  fix was to switch from a flat counter to a tag-reason stack (`_tag_stack`) so
  each `</tag>` undoes exactly what its `<tag>` did. The lesson is that AI-style
  "stateful counter" parsers look right until you nest two reasons for the same
  tag — symmetric push/pop is more robust.

- **Wikipedia returned 403 Forbidden** on the first live ingest from inside the
  container. The MediaWiki API enforces `https://w.wiki/4wJS` — every client
  must set a User-Agent identifying itself. `httpx.AsyncClient`'s default UA is
  blocked. AI had not added one because Wikipedia's docs page mentions the
  policy but the API responses don't fail with a clear message in local
  testing (only some IP ranges enforce it). Caught only when running the
  containerised stack against the real public API. Fix: added
  `User-Agent: VentureRAG/0.1 (https://github.com/venture-rag; takehome) httpx`
  to the scraper's persistent `AsyncClient` headers. Pure ops bug — not code
  logic — but the kind reviewers care about because it's the difference between
  "works on my machine" and "works for the reviewer's machine."

- **Chunker double-counted nested Wikipedia sections.** The MediaWiki API
  returns sections in a flat list ordered by appearance, but level-2 sections
  ("Initial release") are *contained* in their level-1 parent ("Versions")
  when you scrape the rendered HTML. The first scraper version put the same
  paragraph in *both* parent and child sections, so the chunker dutifully
  emitted the same chunk twice. Live demo showed Sources panel with 4 entries
  for one question but the same text in two of them. Fix: chunker dedupes by
  exact chunk text before upserting + added `test_duplicate_chunk_text_is_deduplicated`
  regression test. AI had built section-split logic that was *correct in
  isolation* but wrong against real MediaWiki output — only caught at the
  data layer.

- **Concurrent same-URL POST requests raced past the idempotency check.**
  A slow first ingest (CPU summarisation, ~90s) plus an impatient retry from
  the browser caused two ingests to fire for the same URL simultaneously.
  Both passed the `collection_has_points` check (collection didn't exist
  yet), both scraped, both embedded, both upserted → 42 chunks in Qdrant
  where there should have been 21. Classic TOCTOU race. Fix: per-article-id
  `asyncio.Lock` in `app.state.ingest_locks`; concurrent requests for the
  same URL serialise and the second one sees the cached metadata.
  Regression test `test_concurrent_ingest_of_same_url_serialises` asserts
  the scraper is called only once across two `asyncio.gather`'d requests.

- **3B model intermittently ignored the "cite every fact" instruction.**
  First version of `CHAT_PROMPT_V1` had abstract rules ("Cite each fact as
  [1], [2]"). Live testing showed llama3.2:3b would sometimes emit a fully
  factual answer with zero `[n]` tokens — citation validator caught this and
  returned `valid_citations: 0`. Two-part fix: (a) added a **few-shot example**
  to the prompt showing the desired citation style — 3B models follow concrete
  examples much better than abstract rules; (b) added a defensive ⚠ warning
  banner in `RagEngine` when retrieval succeeded but the LLM emitted no valid
  citations. Distinguish three post-LLM scenarios: genuine refusal (sentinel
  present → no warning), grounded answer (≥1 valid citation), ungrounded
  answer (factual text + 0 citations → warning).

- **Frontend Sources panel showed only the *latest* turn's chunks.** The
  initial layout had `App.tsx` keep `latestCitations = history[length-1]`
  and a single `SourcePanel` aside. After 3 questions, scrolling back to the
  first answer left the user looking at the *third* question's sources next
  to the *first* question's answer. Fix: collapsed the side panel; moved
  sources **inline per Q&A turn** as collapsible `<details>` blocks. Each
  turn keeps its own evidence attached to its own answer. Bonus: added
  `cited: bool` to the `Citation` schema so all `k` retrieved chunks appear
  in the panel with an `unused` badge on the ones the LLM didn't reference —
  reviewer can see the full retrieval evidence, not just the cited subset.

## Observations on the AI-driven workflow

- Two rounds of external review on the plan caught two real mistakes I would have
  shipped: (a) UUID collection IDs instead of SHA256, losing idempotency; (b) using
  the `wikipedia` PyPI package instead of the MediaWiki API directly, losing
  structure. The first plan was a "B+"; pushing back on it turned it into something
  I'd actually ship.
- Citation validation was the single highest-ROI addition. Without it, the LLM
  silently emits `[5]` when only 4 chunks were retrieved and the grounding contract
  is broken without any visible error.
- The temptation to add structlog + request_id correlation, multi-file ADRs, and an
  LLM-as-judge eval harness was real. All three were rejected as scope creep
  inappropriate for an 8–12 hour take-home.

## What I would change with another two days

- **Streaming chat responses** (SSE) — better UX, more code to test correctly.
- **Hybrid retrieval** — combine BM25 + dense embeddings; meaningful on long
  articles where rare proper nouns matter (e.g. specific dates, paper names).
- **Reranker** — cross-encoder rerank of top-20 → top-4 would improve answer
  quality noticeably for ambiguous questions.
- **Persistent article cache** — currently the in-memory `article_id → metadata`
  map is lost on backend restart. Redis or a tiny SQLite would fix it.
- **LLM-as-judge eval harness** — score answers against a gold set of 20–30
  questions with GPT-4 as the judge, run weekly, track regressions.
- **structlog + OpenTelemetry** — proper observability with request IDs threaded
  through every adapter call.
- **Auth and multi-article history** — explicitly out-of-scope per the brief, but
  the natural next layer.
- **Token-budget-aware history truncation** — currently truncates to last 4
  messages; better would be to truncate to a token budget that leaves room for
  retrieved chunks.
- **Configurable chunking** — different article shapes (lists, tables, prose) want
  different chunk strategies. Currently one-size-fits-all.

## Honest limitations of the current build

- llama3.2:3b is modest. Answers are correct when grounded but phrasing is
  sometimes awkward. A 7B model would noticeably help; the brief explicitly
  accepts 3B-class.
- First `docker compose up` (Mode B) downloads ~3 GB of model. README documents
  this and recommends Mode A (host Ollama) precisely to avoid the bad first
  impression.
- The in-memory metadata map means a backend restart loses all summaries (but
  not the indexed chunks in Qdrant). Re-ingesting the same URL after restart
  rebuilds the summary; the embeddings are skipped thanks to idempotent
  `ensure_collection`.
