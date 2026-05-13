# ADR-0001: Stack Choices for the RAG-over-Wikipedia Application

**Status:** Accepted
**Date:** 2026-05-11
**Decision-makers:** the author (in dialogue with Claude Code, Opus 4.7)

This is the **only** ADR in this project. Multiple ADR files for a take-home of
this size would duplicate content already present in [DESIGN.md](../../DESIGN.md).
The intent is to capture *that* decisions were made consciously, not to recreate
the design document in a different format.

---

## Context

The brief is a containerised RAG chat application over a Wikipedia article with a
local LLM, with explicit weighting on AI-driven workflow, testability,
containerisation, and grounded answers. The brief is language-agnostic on the
stack but caps the work at 8–12 hours and warns against scope creep and
"sprawling" solutions.

Several stack choices were available; each carried trade-offs that needed to be
made deliberately rather than by default.

---

## Decision

| Concern | Choice | One-line reason |
|---------|--------|-----------------|
| Backend framework | **FastAPI** (Python 3.11) | Async-first, pydantic-native, small image, matches the async clients used downstream. |
| Frontend | **React + Vite + TypeScript** | Fastest dev loop for a single-screen SPA; TS catches contract drift against the backend. |
| LLM runtime | **Ollama** with `llama3.2:3b` | Brief explicitly suggests Ollama; 3B model is reviewer-friendly. |
| Embeddings | **`nomic-embed-text` via Ollama** | Local-only (rubric); 768-dim; reuses the Ollama HTTP API → one fewer moving part. |
| Vector store | **Qdrant** (`v1.11.0`) | Best containerisation story; production-grade filtering; clean async Python client. |
| Article source | **MediaWiki API** (`action=parse`) | Direct API, structured sections preserved, more testable than the `wikipedia` PyPI wrapper. |
| Chunking | **Token-aware** via `langchain-text-splitters` `RecursiveCharacterTextSplitter.from_tiktoken_encoder()` — 450 tokens / 80 overlap | Token boundary is closer to LLM/embedder reality; the only LangChain sub-package used. |
| Collection ID | **`article_{sha256(normalised_url)[:16]}`** | Deterministic → idempotent re-ingest. UUIDs would re-do embedding work on every ingest. |
| Citation strategy | **Inline `[n]` with post-generation validation** | Strongest grounding guarantee — invalid `[n]` is stripped, not trusted. |
| Logging | **stdlib `logging` + JSON formatter** (~10 lines) | Gives the maturity signal without a `structlog` dependency. |
| Run modes | **Mode A** (host Ollama, recommended) + **Mode B** (containerised, `--profile with-ollama`) | Moves the 3 GB model pull *outside* `docker compose up` for a better reviewer first impression. |
| Tests | **`pytest` + `respx` + `testcontainers`** | Deterministic units, real Qdrant for one end-to-end integration test, no GPU required in CI. |

The full rationale, alternatives considered, and explicit *rejections* live in
[DESIGN.md §2 — Tradeoffs (Considered & Rejected)](../../DESIGN.md#2-tradeoffs-considered--rejected).
This ADR is the index; DESIGN.md is the body.

---

## Consequences

### Positive

- The brief's "swap-friendly abstractions" criterion is met via three
  `Protocol`s (`LLMClient`, `Embedder`, `VectorStore`); each concrete adapter
  is one file.
- A reviewer who installs Ollama and runs `docker compose up` is on a working
  app inside ~30 seconds — no model pull during compose.
- Re-ingesting the same URL is idempotent, which makes the demo and the tests
  cheaper and the system more debuggable.
- The grounding-pipeline tests are deterministic, so coverage and CI don't
  depend on LLM output quality.

### Negative

- The in-memory metadata map (`article_id → {title, summary}`) is lost on
  backend restart. Re-ingesting the same URL rebuilds it cheaply (embeddings
  are skipped); the Qdrant collection itself persists.
- Token counts via `cl100k_base` are approximate for Llama's actual tokenizer
  (within ~10%). Acceptable as a budgeting proxy.
- llama3.2:3b is modest. Answers are correct when grounded but phrasing is
  sometimes awkward. A 7B model would help noticeably; the brief explicitly
  accepts 3B-class models.

### Neutral

- The frontend uses Tailwind via CDN — no PostCSS pipeline. This is enough
  for a single screen and keeps the frontend build under 10 seconds.

---

## When to revisit

- If the application needs to support concurrent users or multi-article
  history, the in-memory metadata map should move to Redis or SQLite.
- If a stronger LLM becomes available locally and demonstrably improves
  answer quality, swap the `CHAT_MODEL` env var; no code change required
  because the LLM is behind a `Protocol`.
- If retrieval quality becomes the bottleneck, a cross-encoder reranker
  fits cleanly between `VectorStore.search` and prompt construction in
  `RagEngine`. Tracked in [NOTES.md](../../NOTES.md) under "with another
  two days."
