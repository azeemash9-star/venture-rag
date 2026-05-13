# TASKS — Execution Log

This file is the ordered, decomposed task list the build followed. Each row is a
discrete unit of work; each row maps to one logical commit. The **Mode** column
records how the work was done:

- ✋ — primarily hand-written (judgement-heavy work like the planning docs,
  protocols, the RAG core, prompts).
- AI — primarily AI-generated then reviewed (scaffolding, repetitive adapters,
  exhaustive test cases once the spec was nailed down).
- ✋ + AI — collaborative.

The **Status** column is updated as work proceeds: `todo` → `in-progress` → `done`.
Where the AI got something wrong and I had to correct it, a note links to the
specific entry in [NOTES.md](NOTES.md).

**Final state:** all 28 tasks `done`. 114 backend tests pass at 93.89% coverage; 22 frontend tests pass at ≥98% coverage. Live end-to-end demo evidence in [`docs/screenshots/`](docs/screenshots/).

---

## Plan & Documentation

| # | Task | Mode | Status | Notes |
|---|------|------|--------|-------|
| 1 | `.gitignore`, `.dockerignore`, open `NOTES.md` as a running scratchpad | ✋ | done | |
| 2 | Write `REQUIREMENTS.md` v1 (FRs, NFRs incl. coverage targets, in/out scope, assumptions, open questions) | ✋ | done | |
| 3 | Write `DESIGN.md` v1 (architecture, tradeoffs, grounding guarantees, contracts, prompts, sequence diagrams, failure modes) | ✋ + AI | done | Two external review rounds before lock-in |
| 4 | Write `TASKS.md` v1 mirroring the locked plan | ✋ | done | This file |
| 5 | Write `docs/adr/0001-stack-choices.md` (single ADR pointer to DESIGN.md) | ✋ | done | |

## Backend — scaffolding & contracts

| # | Task | Mode | Status | Notes |
|---|------|------|--------|-------|
| 6 | Scaffold backend: `pyproject.toml` (Python 3.11 pinned), ruff, pytest, coverage config, FastAPI skeleton with `/healthz`, JSON logging | AI | done | |
| 7 | Define `Protocol`s in `adapters/protocols.py` (`LLMClient`, `Embedder`, `VectorStore`) + pydantic request/response schemas in `models/schemas.py` | ✋ | done | Spine of the architecture — hand-written. Later extended `Citation` with `cited: bool` flag |

## Backend — services & adapters (bottom-up so each commit can be tested in isolation)

| # | Task | Mode | Status | Notes |
|---|------|------|--------|-------|
| 8 | Implement `WikipediaScraper` against the MediaWiki API + URL normaliser + unit tests with fixture JSON | AI + ✋ tests | done | **2 AI bugs caught** during testing: (a) reference-marker stripper only handled `<sup>`, not `<span>`; (b) flat skip-counter broke on nested spans. Fixed with tag-reason stack. See NOTES.md. Also caught live: missing User-Agent header → Wikipedia 403 — fixed. |
| 9 | Implement token-aware `Chunker` (`from_tiktoken_encoder`, 450/80) + unit tests (boundary cases) | AI + ✋ tests | done | **Real bug caught live:** Wikipedia's nested sections (level-2 inside level-1) caused parent + child to both contain child text → duplicate chunks in Qdrant. Added text-dedupe + regression test |
| 10 | Implement `OllamaEmbedder` adapter (timeout 10s, 1 retry) + `respx` tests | AI | done | |
| 11 | Implement `QdrantStore` adapter (incl. `ensure_collection` idempotency, `collection_has_points`) + tests | AI | done | AI initially used sync `qdrant_client`; corrected to `AsyncQdrantClient` |
| 12 | Implement `OllamaLLMClient` adapter (timeout 60s, 2 retries with backoff) + tests | AI | done | |
| 13 | Write `app/services/prompts.py` (`SUMMARY_PROMPT_V1`, `CHAT_PROMPT_V1` as constants) + `test_prompts.py` guardrail tests | ✋ | done | Later strengthened CHAT prompt with few-shot example after live testing showed 3B model intermittently ignored citation rule. See DESIGN.md §7.2 |
| 14 | Implement `Summariser` service + tests | AI + ✋ prompt | done | Later tuned `max_tokens=250` and input cap to 3 KB after live testing — 3B summary on CPU was exceeding nginx proxy timeout |
| 15 | Implement `RagEngine`: retrieve → refusal-short-circuit → grounded prompt → **citation validation** → return. Full test suite incl. citation invariants and history truncation | ✋ core, AI tests | done | The most important file in the build. Later extended to distinguish 3 post-LLM scenarios: refusal sentinel, grounded answer, ungrounded answer (with ⚠ banner). Also extended response to include ALL retrieved chunks with `cited: bool` flag (UX transparency). See DESIGN.md §3 (G-2) |

## Backend — API wiring

| # | Task | Mode | Status | Notes |
|---|------|------|--------|-------|
| 16 | Wire `/api/ingest` (with SHA256 collection ID + idempotency check) and `/api/chat` routes; lifespan-managed dependency wiring | AI | done | **Real bug caught live:** concurrent same-URL POSTs raced past idempotency check and double-upserted chunks. Added per-article `asyncio.Lock` + regression test `test_concurrent_ingest_of_same_url_serialises` |
| 17 | Bare-metal smoke test: host Ollama + Qdrant in docker; ingest the locked demo article, run 3 questions end-to-end | ✋ | done | First end-to-end run exposed the Wikipedia User-Agent issue (above) and the nginx proxy timeout being too short for CPU-bound summarisation. Both fixed before frontend work |

## Frontend

| # | Task | Mode | Status | Notes |
|---|------|------|--------|-------|
| 18 | Scaffold Vite + React + TS frontend; Tailwind via CDN | AI | done | |
| 19 | Implement `UrlForm`, `Summary`, `ChatBox`, `SourcePanel`, `api/client.ts` + Vitest tests; drive to ≥ 75% | AI + ✋ review | done | Later refactored: removed separate `SourcePanel` aside, moved sources **inline per Q&A turn** as collapsible `<details>` block. Each turn keeps its own sources — no cross-turn source leakage. Final frontend coverage: ≥98% |

## Containerisation

| # | Task | Mode | Status | Notes |
|---|------|------|--------|-------|
| 20 | Backend `Dockerfile` (`python:3.11-slim-bookworm`, multi-stage) | AI | done | AI initial draft tried to `COPY README.md` into the backend context (which is `./backend/`, no README); replaced with explicit pinned `pip install` |
| 21 | Frontend `Dockerfile` (`node:20-alpine` build → `nginx:alpine` serve) + `nginx.conf` proxying `/api/*` | AI | done | Bumped `proxy_read_timeout` 120s → 300s after live test showed summarisation could exceed 60s on CPU |
| 22 | `docker-compose.yml`: Mode A (qdrant + backend + frontend, host Ollama); `--profile with-ollama` for Mode B; pin all image tags | ✋ | done | Removed Qdrant healthcheck (image is distroless — `CMD-SHELL` probes fail); moved backend host port from `8000:8000` to `8001:8000` after Docker Desktop's vpnkit leaked port 8000 across restarts |
| 23 | `.env.example`; secret scan | ✋ | done | `git grep -nE "(sk-\|api[_-]?key\|BEGIN.*PRIVATE)"` returns nothing |

## Tests — eval & integration

| # | Task | Mode | Status | Notes |
|---|------|------|--------|-------|
| 24 | Write `tests/evals/test_grounding.py` (3 deterministic cases, stub LLM, citation validation focus) | ✋ | done | Updated after `Citation.cited` flag added: case 1 asserts cited subset = `[1,2]`, case 2 asserts hallucinated `[5]` stripped from cited subset |
| 25 | Write `tests/integration/test_end_to_end.py` (testcontainers Qdrant + `respx` Ollama stub + idempotency assertion) | ✋ | done | Real Qdrant via testcontainers; LLM stubbed with `respx` for determinism |

## Coverage & docs

| # | Task | Mode | Status | Notes |
|---|------|------|--------|-------|
| 26 | Drive backend coverage to ≥ 85%; commit HTML report to `docs/coverage/` + screenshot to `docs/screenshots/` | ✋ | done | Achieved 93.89% backend, 98.96% frontend. HTML committed at `docs/coverage/` and `docs/coverage-frontend/` |
| 27 | Record 2–4 min screen capture demoing the locked article (3 scripted questions: factual, citation-heavy, refusal); commit to `docs/screenshots/` | ✋ | done | 5 PNG screenshots in `docs/screenshots/` covering: full app overview, tight per-fact citations, multi-citation grounded answer, honest refusal, multi-source grounding |
| 28 | Write `README.md` — **"Reviewer Quickstart" at the very top** (4 commands, Mode A), then prerequisites, Mode B fallback, troubleshooting, project layout | ✋ | done | First impression for the reviewer |

---

## Locked Demo Article

- **Primary:** [https://en.wikipedia.org/wiki/Llama_(language_model)](https://en.wikipedia.org/wiki/Llama_(language_model))
  — recent enough that a 3B Llama almost certainly hasn't memorised it, so
  retrieved-chunk grounding is *demonstrably* doing the work.
- **Backup:** [https://en.wikipedia.org/wiki/Retrieval-augmented_generation](https://en.wikipedia.org/wiki/Retrieval-augmented_generation)
  — meta-fitting, but the model may have seen it during training.

### Scripted demo questions

1. **Factual / retrieval-heavy:** "What datasets was Llama trained on?"
   — retrieves "Training datasets" chunk, cites `[1]` per fact.
2. **Multi-fact, multi-citation:** "What versions of Llama have been released and when?"
   — multi-chunk answer, `[2] [3] [4]` cited.
3. **Out-of-scope (must refuse):** "What is the capital of France?"
   — clean refusal `"I don't see that in the article."`, 0 cited / 4 retrieved, all chunks marked `unused`.

---

## What the AI got wrong (running log — see [NOTES.md](NOTES.md))

Authentic, build-specific corrections — not generic confessions. Brief §6 asks
for this explicitly.

1. **Scraper only stripped `<sup class="reference">`, missed `<span class="reference">`** — fixed in HTML parser.
2. **Flat `_skip_depth` counter** broke on nested `<span>` tags — refactored to a tag-reason stack.
3. **AI's stateful HTML parsers** are a smell — symmetric push/pop per element is more robust.
4. **Integration test off-by-one** — asserted embedder counter unchanged across re-ingest, but the chat in between had also embedded a question. Snapshot taken at wrong point in time.
5. **AI initially wrote sync `qdrant_client.QdrantClient`** — corrected to `AsyncQdrantClient` for the async path.
6. **AI's citation validator allowed `[0]`** — fixed bounds check to `1 ≤ n ≤ k`.
7. **AI Dockerfile tried `COPY README.md`** from a backend-scoped build context where the README doesn't exist — fixed by pinning deps explicitly in the Dockerfile.
8. **Live: Wikipedia returned 403 (no User-Agent)** — Wikimedia's bot policy. Added a real UA string to `httpx.AsyncClient`. Pure ops bug, not code logic.
9. **Live: Concurrent same-URL POSTs raced past idempotency check** → 2× upserts → duplicate chunks → multiple identical-text citations in Sources panel. Added `asyncio.Lock` per article-id + regression test.
10. **Live: 3B model intermittently ignored "cite every fact" rule** — strengthened prompt with a few-shot example showing `[1]` usage. Added ungrounded-answer warning banner as second line of defence.
