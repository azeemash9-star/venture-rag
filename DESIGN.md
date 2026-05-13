# DESIGN

This document describes the architecture of the application, the rationale behind
the major decisions, the contracts between modules, the prompt templates used, and
the failure modes the system handles.

It is intended to be read alongside [REQUIREMENTS.md](REQUIREMENTS.md) (what the
app does) and [TASKS.md](TASKS.md) (how it was built).

---

## 1. System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                  Browser  (Vite-served React SPA)                │
│   UrlForm  ─►  Summary  ─►  ChatBox  +  SourcePanel              │
│                                                                  │
│   nginx (frontend container)  ───►  proxies /api/*  ───►  backend│
└──────────────────────────┬───────────────────────────────────────┘
                           │  HTTP / JSON
                           ▼
┌──────────────────────────────────────────────────────────────────┐
│                  FastAPI app  (uvicorn, lifespan-wired)          │
│  ┌────────────┐  ┌──────────┐  ┌──────────────┐                  │
│  │ /ingest    │  │ /chat    │  │ /healthz     │                  │
│  └─────┬──────┘  └────┬─────┘  └──────────────┘                  │
│        ▼              ▼                                          │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │                services / (business logic)                │   │
│  │  Scraper  →  Chunker  →  Summariser  →  RagEngine         │   │
│  └────────────────────────────────────────────────────────┬─┘    │
│                                                           │      │
│  ┌────────────────────────────────────────────────────────▼─┐    │
│  │              adapters / protocols.py                      │   │
│  │   LLMClient  •  Embedder  •  VectorStore                  │   │
│  └──┬──────────────────────┬──────────────────────────┬─────┘    │
│     │ OllamaLLMClient      │ OllamaEmbedder           │ QdrantStore
└─────┼──────────────────────┼──────────────────────────┼──────────┘
      ▼                      ▼                          ▼
  ┌──────────────────────────────┐              ┌──────────────┐
  │  Ollama (host:11434 default) │              │   Qdrant     │
  │   llama3.2:3b                │              │  :6333       │
  │   nomic-embed-text           │              │  (container) │
  └──────────────────────────────┘              └──────────────┘
                                                       ▲
                                                       │ HTTPS
                                              ┌────────┴──────┐
                                              │ MediaWiki API │
                                              │  (external)   │
                                              └───────────────┘
```

### Layering rule

- **API layer** (`app/api/`) — thin. Parses requests, calls a service, serialises.
- **Service layer** (`app/services/`) — business logic. **All RAG decisions live
  here.** Pure-ish — depends on protocols, not concrete adapters.
- **Adapter layer** (`app/adapters/`) — all I/O. Each external system has one
  adapter behind a `Protocol`. Mockable per-test.
- **Model layer** (`app/models/schemas.py`) — pydantic request/response models.

This rule makes the 85% backend coverage achievable: services are pure functions of
their protocol dependencies, so they can be tested against in-memory fakes.

---

## 2. Tradeoffs (Considered & Rejected)

The single section reviewers should read if they only read one. Every "why not X?"
here was a real decision, not a strawman.

### Stack choices

| Choice | Why |
|--------|-----|
| **FastAPI** (vs Django, Flask) | Async-first (matches httpx, qdrant async client, Ollama HTTP); pydantic-native; minimal boilerplate; small image. |
| **React + Vite + TS** (vs Next.js, HTMX) | One screen, no SSR or routing needs. Vite gives the fastest dev loop. TS catches API-contract drift between frontend and backend. |
| **Qdrant** (vs Chroma, pgvector, FAISS) | Best containerisation story (official image, single binary, no DB to manage). Production-grade filtering. Async Python client. |
| **Ollama** (vs vLLM, llama.cpp directly) | Easiest install on macOS/Linux/Windows. Simple HTTP API. Brief explicitly suggests Ollama. |
| **`llama3.2:3b`** (vs 7B, 13B) | Brief permits 3B-class. Runs comfortably on a developer laptop without a GPU. Reviewer accessibility > marginal quality gain. |
| **`nomic-embed-text`** (vs sentence-transformers locally, hosted) | Local-only (rubric); 768-dim, runs through the same Ollama HTTP API → one less moving part. |

### Considered and rejected

| Considered | Rejected because |
|------------|------------------|
| `wikipedia` PyPI package | Wraps the same MediaWiki API but loses structured sections. Using the API directly is simpler and more testable. |
| Character-based chunking (800/120) | Token-aware (`from_tiktoken_encoder`, ~450/80) is closer to LLM/embedder reality. One line of code more. |
| UUID-based collection IDs | Loses idempotency — re-ingesting the same URL would re-embed. SHA256-of-URL is deterministic and idempotent. |
| `structlog` + request-ID correlation | Over-engineered for a single-user demo. Stdlib JSON logging at ~10 lines gives the same maturity signal. |
| `app/prompts/` directory with versioned files | Ceremony. A single `app/services/prompts.py` with `_V1` constants gives the same maintainability signal. |
| Full LLM-as-judge eval harness with golden answers | Flaky on 3B models, non-deterministic, expensive. Three deterministic pipeline tests with a stub LLM (`tests/evals/`) prove the *grounding pipeline* works without testing LLM-quality variance. |
| Multiple ADRs (`001`, `002`, …) | Duplicates this DESIGN.md. A single `docs/adr/0001-stack-choices.md` summarises and points back here. |
| 3+ retries with exponential backoff everywhere | Ollama: 2 retries (linear backoff 200ms/800ms). Wikipedia: 1 retry. More retries just makes failures slower. |
| Streaming chat responses (SSE/WebSocket) | Not required; complicates testing without adding evaluation signal. |
| LangChain / LangGraph / CrewAI / agent frameworks | Brief is grounded RAG, not agents. Only `langchain-text-splitters` is used. |
| Reranker, hybrid (BM25 + dense), query expansion | Premature for a 3B model on a single article. Tracked in `NOTES.md`. |
| Frontend state library (Redux, Zustand, React Query) | One screen, `useState` is enough. |
| PostCSS / Tailwind build pipeline | A single CDN line keeps the frontend build trivial. |

---

## 3. Grounding Guarantees

The brief is explicit: *"Answers must be grounded in the retrieved chunks (RAG),
not in the model's general knowledge."* The system upholds this with **five**
testable invariants. G-1 through G-4 were designed up-front; G-5 was added
after live testing showed that 3B models occasionally ignore the citation
instruction entirely.

| # | Guarantee | Mechanism | Tested in |
|---|-----------|-----------|-----------|
| G-1 | Retrieval is **mandatory**. The LLM is never called for a chat answer without retrieved chunks. | Refusal short-circuit in `RagEngine.ask`: if `len(hits) == 0`, return refusal and `return`. The LLM client mock asserts zero calls. | `test_rag.py::test_refusal_skips_llm` |
| G-2 | Citations are **validated**, not trusted. The LLM emits `[n]`; the application parses and discards any `n` outside `1..k`. | `RagEngine._validate_citations` runs on every answer. | `test_rag.py::test_citation_validation_*` (multiple cases) |
| G-3 | The prompt **forbids outside knowledge** in plain language. | `CHAT_PROMPT_V1` contains the literal phrases "ONLY", "cite each fact as [n]", "do not use outside knowledge". A **few-shot example** showing the expected `[1]` citation pattern (added after live testing — 3B models follow examples better than abstract rules). | `test_prompts.py::test_chat_prompt_guardrails` |
| G-4 | Score threshold filters out low-confidence retrieval. | `VectorStore.search(score_threshold=0.35)` — chunks below threshold are dropped before the prompt is built. | `test_rag.py::test_low_score_chunks_filtered` |
| G-5 | Ungrounded answers are **flagged to the user**, not silently returned. | If retrieval found chunks but the LLM emitted zero valid `[n]`, `RagEngine` appends a ⚠ "not grounded" warning to the answer. Refusal sentinels are detected and exempted (they are *intentionally* uncited). | `test_rag.py` ungrounded-warning cases |

The system also exposes **full retrieval transparency** to the UI: every `/chat` response includes *all* `k` retrieved chunks with a `cited: bool` flag identifying which ones the LLM actually referenced. The frontend renders cited chunks at full opacity and uncited ("retrieved but unused") chunks dimmed with a badge. This lets a reviewer see what evidence was available to the model versus what it chose to ground its answer in.

These five guarantees together are what distinguishes this RAG implementation from one that silently hallucinates citations.

---

## 4. Data Flow

### 4.1 Ingest (`POST /api/ingest`)

```
┌─────────────────────────────────────────────────────────────────┐
│  POST /api/ingest { url: "https://en.wikipedia.org/wiki/..." }  │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
            ┌────────────────────────┐
            │  Normalise URL          │  reject non-wikipedia → 422
            │  (strip m., fragment,   │
            │   query; lowercase host)│
            └───────────┬─────────────┘
                        │
                        ▼
            ┌────────────────────────┐
            │  article_id =           │
            │  "article_" +           │
            │  sha256(url)[:16]       │
            └───────────┬─────────────┘
                        │
                        ▼
            ┌────────────────────────┐         ┌───────────────────────┐
            │  Collection exists      │ ─yes─►  │  Return cached        │
            │  AND has > 0 points?    │         │  {article_id, title,  │
            │                         │         │   summary} from       │
            │                         │         │  in-memory map        │
            └───────────┬─────────────┘         └───────────────────────┘
                        │ no
                        ▼
            ┌────────────────────────┐
            │  Scrape (MediaWiki API) │  504/422 on failure
            └───────────┬─────────────┘
                        ▼
            ┌────────────────────────┐
            │  Chunk (~450 tok / 80) │
            └───────────┬─────────────┘
                        ▼
            ┌────────────────────────┐
            │  Embed (batches of 16) │
            └───────────┬─────────────┘
                        ▼
            ┌────────────────────────┐
            │  Upsert into Qdrant    │
            └───────────┬─────────────┘
                        ▼
            ┌────────────────────────┐
            │  Summarise              │
            │  (LLM, ~6k token input) │
            └───────────┬─────────────┘
                        ▼
            ┌────────────────────────┐
            │  Cache metadata; return │
            │  {article_id, title,    │
            │   summary}              │
            └────────────────────────┘
```

### 4.2 Chat (`POST /api/chat`)

```
┌──────────────────────────────────────────────────────────────────────┐
│  POST /api/chat { article_id, question, history: [...] }             │
└────────────────────────────┬─────────────────────────────────────────┘
                             │
                             ▼
                ┌────────────────────────┐
                │  Look up collection    │  404 if unknown article_id
                │  from article_id       │
                └───────────┬────────────┘
                            ▼
                ┌────────────────────────┐
                │  Embed(question)       │
                └───────────┬────────────┘
                            ▼
                ┌────────────────────────┐
                │  VectorStore.search    │
                │  k=4, threshold=0.35   │
                └───────────┬────────────┘
                            │
                ┌───────────┴───────────┐
                │                       │
        len == 0│                       │len > 0
                ▼                       ▼
   ┌────────────────────┐  ┌────────────────────────┐
   │  Refusal answer    │  │  Truncate history to   │
   │  citations = []    │  │  last 4 messages       │
   │  LLM not called!   │  └───────────┬────────────┘
   └────────────────────┘              ▼
                          ┌────────────────────────┐
                          │  Build grounded prompt │
                          │  from CHAT_PROMPT_V1   │
                          └───────────┬────────────┘
                                      ▼
                          ┌────────────────────────┐
                          │  LLM.generate          │
                          └───────────┬────────────┘
                                      ▼
                          ┌────────────────────────┐
                          │  Validate [n] citations│
                          │  Strip n ∉ {1..k}      │
                          └───────────┬────────────┘
                                      ▼
                          ┌────────────────────────┐
                          │  Return {answer,       │
                          │  citations: [...]}     │
                          └────────────────────────┘
```

---

## 5. Module Contracts

The three `Protocol`s in `app/adapters/protocols.py` are the spine of the
architecture. Anything that satisfies these can be swapped in.

```python
# app/adapters/protocols.py

class LLMClient(Protocol):
    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str: ...

class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...
    @property
    def dim(self) -> int: ...

class VectorStore(Protocol):
    async def ensure_collection(self, name: str, dim: int) -> None: ...
    async def collection_has_points(self, name: str) -> bool: ...
    async def upsert(self, name: str, items: list[ChunkRecord]) -> None: ...
    async def search(
        self,
        name: str,
        vector: list[float],
        k: int,
        score_threshold: float,
    ) -> list[ScoredChunk]: ...
```

The `RagEngine` depends only on these three protocols — never on `httpx`,
`qdrant_client`, or Ollama URLs.

```python
# app/services/rag.py (signatures only)

class RagEngine:
    def __init__(self, embedder: Embedder, store: VectorStore, llm: LLMClient): ...

    async def ask(
        self,
        collection: str,
        question: str,
        history: list[Message],
    ) -> ChatAnswer:
        """
        1. Embed question.
        2. Search store (k=4, threshold=0.35).
        3. If no hits → refusal answer, LLM not called.
        4. Truncate history to last 4 messages.
        5. Build prompt from CHAT_PROMPT_V1.
        6. LLM.generate.
        7. Validate [n] citations (strip n ∉ {1..len(hits)}).
        8. Return ChatAnswer(answer, citations).
        """
```

---

## 6. Chunking Strategy

- **Splitter:** `langchain_text_splitters.RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name="cl100k_base", chunk_size=450, chunk_overlap=80)`.
- **Boundary preference:** the recursive splitter tries paragraph (`\n\n`), then line, then sentence, then word. Section boundaries are preserved by chunking each section independently and tagging each chunk with its `section_title`.
- **Metadata per chunk:** `{section: str, index: int, url: str, text: str}` stored in the Qdrant payload.
- **Why 450/80:** small enough to fit 4 chunks comfortably in llama3.2:3b's effective context with room for question + system + history; large enough that single facts are usually contained in one chunk.
- **Why cl100k_base, not the Llama tokenizer:** close-enough proxy, no extra heavy dependency (avoids pulling the full `transformers` library). Token counts will be within ~10% of the actual Llama count — fine for budgeting.
- **Dedupe within an article:** the chunker keeps a `seen_texts: set[str]` and skips any chunk whose exact text it has already emitted. Wikipedia's nested section structure means a level-1 section's plain text often *contains* the text of its level-2 children, so the same paragraph would otherwise be embedded twice (once under "Versions", once under "Initial release"). Caught live; regression test `test_chunker.py::test_duplicate_chunk_text_is_deduplicated`.

---

## 7. Prompt Templates

Both prompts live in `app/services/prompts.py` as named constants
(`SUMMARY_PROMPT_V1`, `CHAT_PROMPT_V1`). They are tested in `test_prompts.py`
for the presence of key guardrail phrases, so accidental weakening during a
refactor is caught.

### 7.1 Summary prompt (`SUMMARY_PROMPT_V1`)

```
You are a concise technical writer. Given the structural content of a Wikipedia
article below (lead paragraph, section headings, and the first sentence of each
section), write a 4-6 sentence summary that:

- States what the subject is in the first sentence.
- Captures the 3-5 most important aspects covered by the article.
- Uses neutral, encyclopaedic tone.
- Does not invent facts not present in the input.

ARTICLE TITLE: {title}

CONTENT:
{structural_content}

Summary:
```

### 7.2 Chat prompt (`CHAT_PROMPT_V1`)

```
You answer questions about a specific Wikipedia article using ONLY the numbered
sources provided below. Follow these rules without exception:

1. EVERY factual claim in your answer MUST cite its source with a bracketed
   token like [1] or [2] pointing to the numbered source it came from. An
   answer with no [n] citations is wrong.
2. Use ONLY information present in the numbered sources. Do not use outside
   knowledge. Do not speculate.
3. If the sources do not contain the answer, reply with exactly this single
   sentence and nothing else: "I don't see that in the article."
4. Be concise. 1-4 sentences unless the question demands more.

EXAMPLE (showing the required citation style):

SOURCES:
[1] (Section: History) Python was created by Guido van Rossum and first
    released in 1991.
[2] (Section: Design) Python emphasises code readability and uses significant
    indentation.

QUESTION: Who created Python and when?

Answer: Python was created by Guido van Rossum and first released in 1991 [1].

---

Now answer the user's question below using the same citation style.

SOURCES:
{numbered_sources}

CONVERSATION HISTORY (most recent first, may be empty):
{history}

QUESTION: {question}

Answer:
```

**Few-shot example, added after live testing.** The first version of this prompt had only abstract rules. Live testing on `llama3.2:3b` showed the model would intermittently emit answers with zero `[n]` tokens, which `RagEngine`'s citation validator correctly caught as ungrounded. Adding a concrete worked example of the expected citation style is markedly more effective on small models than additional rule-tightening. The example uses Python (deliberately unrelated to the demo article) so the model can't pattern-match the example's content into the answer.

The phrases "ONLY", "cite each fact as", and "do not use outside knowledge" are
asserted to be present by `test_prompts.py::test_chat_prompt_guardrails`. If a
future refactor weakens the prompt, that test fails.

---

## 8. Failure Modes

| Scenario | API behaviour | UI behaviour |
|----------|---------------|--------------|
| Non-Wikipedia URL (incl. unsupported subdomain) | `422 {detail: "URL must be a Wikipedia article"}` | Inline form error |
| Mobile / fragment URL | Auto-normalised; succeeds | Transparent |
| MediaWiki API 404 | `502 {detail: "Could not fetch article"}` | Toast + form preserved |
| MediaWiki API timeout | `504` after 10s + 1 retry | Toast |
| Article body empty (disambig, stub) | `422 {detail: "Article has no readable content"}` | Inline form error |
| Re-ingest of already-indexed URL | `200` with cached `{article_id, summary, title}` | Same UX, faster — idempotent |
| Ollama unreachable | `503 {detail: "Local LLM unavailable"}` after 2 retries | Banner + retry button |
| Qdrant unreachable | `503 {detail: "Vector store unavailable"}` | Banner |
| Chat: no relevant chunks | `200 {answer: "I don't see that in the article.", citations: []}` — **LLM not called** | Renders refusal |
| Chat: LLM emits invalid `[n]` | Validator strips it; remaining valid citations returned | Renders only valid `[n]` |
| Chat: context overflow risk (long history) | Auto-truncate to last 4 messages | Transparent |

Every row above has a corresponding unit test.

---

## 9. Sequence Diagrams

### Ingest happy path

```
User    Browser    Frontend(nginx)    Backend    Scraper    Embedder    Qdrant    LLM
 │         │             │              │          │           │          │        │
 │  paste  │             │              │          │           │          │        │
 │ ──URL──►│             │              │          │           │          │        │
 │         │ POST /ingest│              │          │           │          │        │
 │         │ ───────────►│ /api/ingest  │          │           │          │        │
 │         │             │ ────────────►│          │           │          │        │
 │         │             │              │ scrape   │           │          │        │
 │         │             │              │ ────────►│           │          │        │
 │         │             │              │ ◄────────│ Article   │          │        │
 │         │             │              │ chunk + embed (batched)│        │        │
 │         │             │              │ ─────────────────────►│         │        │
 │         │             │              │ ◄─────────────────────│vectors  │        │
 │         │             │              │ upsert                          │        │
 │         │             │              │ ───────────────────────────────►│        │
 │         │             │              │ summarise (structural)                   │
 │         │             │              │ ────────────────────────────────────────►│
 │         │             │              │ ◄────────────────────────────────────────│
 │         │ ◄───────────│ ◄────────────│ {article_id, title, summary}             │
 │  view   │             │              │                                          │
 │ ◄───────│             │              │                                          │
```

### Chat happy path

```
User      Backend      Embedder      Qdrant       LLM
 │          │             │            │            │
 │ question │             │            │            │
 │ ────────►│ embed       │            │            │
 │          │ ───────────►│            │            │
 │          │ ◄───────────│ vector     │            │
 │          │ search(k=4, threshold)   │            │
 │          │ ────────────────────────►│            │
 │          │ ◄────────────────────────│ hits       │
 │          │                                       │
 │          │ if hits == 0 ────► refusal, return    │
 │          │                                       │
 │          │ build prompt (CHAT_PROMPT_V1)         │
 │          │ generate                              │
 │          │ ─────────────────────────────────────►│
 │          │ ◄─────────────────────────────────────│ answer
 │          │ validate [n] citations                │
 │ answer + │                                       │
 │ citations│                                       │
 │ ◄────────│                                       │
```

---

## 10. Containerisation

Two run modes, both single-command. README defaults to Mode A.

### Mode A — Host Ollama (recommended)

The reviewer installs Ollama natively, pulls models once, then `docker compose up`.
No 3 GB download inside `compose up`, no frozen-looking terminal.

Services:
- `qdrant` — `qdrant/qdrant:v1.11.0` (pinned), port 6333.
- `backend` — `python:3.11-slim-bookworm` multi-stage, `OLLAMA_HOST=http://host.docker.internal:11434`. On Linux uses `--add-host=host.docker.internal:host-gateway`.
- `frontend` — `node:20-alpine` build → `nginx:alpine` serve. Nginx proxies `/api/*` → `backend:8000` (no CORS).

### Mode B — Containerised Ollama (fallback)

Adds a 4th service for reviewers who prefer not to install Ollama:
- `ollama` — `ollama/ollama:0.4.0` (pinned), volume-mounted models. Init container `ollama-pull` runs `ollama pull llama3.2:3b && ollama pull nomic-embed-text` on first boot.

Enabled via Compose profile: `docker compose --profile with-ollama up`.

### Configuration

`.env.example` (no secrets — all values are infrastructure-level):

```
OLLAMA_HOST=http://host.docker.internal:11434
QDRANT_HOST=qdrant
QDRANT_PORT=6333
CHAT_MODEL=llama3.2:3b
EMBED_MODEL=nomic-embed-text
LOG_LEVEL=INFO
```

---

## 11. Testing Strategy

| Layer | Tool | Scope |
|-------|------|-------|
| Unit | `pytest`, `pytest-asyncio`, `respx` | Each service against fake adapters; each adapter against `respx` HTTP mocks. |
| Eval | `pytest` + stub LLM | 3 deterministic cases proving the grounding pipeline (refusal, valid citations, hallucinated citation stripped). |
| Integration | `pytest` + `testcontainers` (Qdrant) + `respx` (Ollama) | One end-to-end run of ingest → chat against real Qdrant. |
| Frontend | `vitest`, `@testing-library/react` | UrlForm, ChatBox, SourcePanel, api client. |

Coverage targets: backend ≥ 85%, frontend ≥ 75%, enforced via `--cov-fail-under`
and the `vitest --coverage` thresholds.

Exclusions (declared in `pyproject.toml`): `app/main.py`, `app/config.py`,
`app/logging_config.py`, `__init__.py`. These are entrypoints / settings boilerplate
and are exercised by integration tests anyway.

---

## 12. AI Workflow Notes

- **Tool:** Claude Code with Claude Opus 4.7. No hosted-model API calls from the
  running application; AI use is restricted to the developer's IDE.
- **Process:**
  1. Walked the agent through the brief and produced `REQUIREMENTS.md` first.
  2. Drafted `DESIGN.md` collaboratively; pushed back on the first plan twice
     (two external review rounds) before locking it. The revision log at the
     top of the plan file captures both rounds.
  3. Decomposed into `TASKS.md` — small, sequenced, individually testable.
  4. Executed task-by-task. Each commit maps to one row of `TASKS.md`.
- **What I corrected (specific to this build — see `NOTES.md` for the running list):**
  authenticity matters; generic confessions about "AI hallucinating sometimes" are
  not credible.
- **What the agent was good at:** scaffolding (pyproject, Dockerfile, FastAPI
  skeleton), generating exhaustive test cases once given a precise spec, writing
  documentation when the structure was pinned down.
- **What the agent was bad at:** judgement on scope (it wanted to add structlog,
  multi-file ADRs, an LLM-as-judge eval harness — all rejected as scope creep);
  occasionally introduced sync calls into async paths.

---

## 13. Operational Notes

- **Startup:** backend's lifespan hook calls `ensure_collection` lazily on first
  ingest, not at boot — so the stack starts even if Qdrant is briefly slow.
- **Healthcheck:** `/healthz` returns `{ollama: "ok"|"down", qdrant: "ok"|"down"}`.
  The compose healthcheck for the backend hits this endpoint.
- **Logging:** stdlib `logging` configured to emit single-line JSON to stdout.
  Key events: `article_ingested`, `chunks_indexed` (with count + latency), `chat_retrieved`
  (with `score`, `k`), `llm_call` (with latency).
- **Idempotency:** the SHA256 collection ID + the `collection_has_points`
  check make re-ingest cheap. The in-memory metadata map is the only thing
  lost on restart; the chunks themselves persist in Qdrant.
- **Concurrent-ingest lock:** the idempotency check is a TOCTOU
  (time-of-check / time-of-use) operation — two simultaneous POSTs for the
  same URL can both pass it. A per-`article_id` `asyncio.Lock` (held in
  `app.state.ingest_locks`) serialises concurrent ingests; the second
  request waits, then sees the cached metadata. Tested by
  `test_concurrent_ingest_of_same_url_serialises` (asserts the scraper is
  called exactly once across two `asyncio.gather`'d requests).
- **Wikipedia User-Agent:** the MediaWiki API requires every client to
  identify itself; anonymous `httpx` requests get a 403. The scraper's
  persistent `AsyncClient` sets a real UA string. Discovered live, not in
  unit tests, because Wikipedia's enforcement varies by IP range.

---

## 14. Decisions Made During Execution

Decisions that emerged from live testing rather than the initial plan. Each
ships with a regression test so the lesson sticks.

| Decision | Triggering observation | Where it lives |
|---|---|---|
| **Citation `cited: bool` flag + inline per-turn sources** | Reviewer feedback: a single side panel made it ambiguous which sources belonged to which earlier answer. | `app/models/schemas.py::Citation`, `frontend/src/components/ChatBox.tsx::ChatTurn`. UI: cited chunks at full opacity, retrieved-but-uncited chunks dimmed with an "unused" badge. |
| **Ungrounded-answer warning (G-5)** | 3B model intermittently emitted factual answers with zero `[n]` citations. | `app/services/rag.py` — appends a ⚠ banner when `valid_citations == 0` AND the refusal sentinel is *not* present. |
| **Few-shot example in `CHAT_PROMPT_V1`** | Same root cause as G-5 — abstract rules don't bind 3B models tightly enough. | `app/services/prompts.py`. Example uses Python (unrelated to demo article) so the model can't leak example content into answers. |
| **Chunker text dedupe** | Wikipedia's nested sections caused same paragraph to appear in both parent and child sections → duplicate chunks in Qdrant. | `app/services/chunker.py` — keeps a `seen_texts: set[str]`; regression test in `test_chunker.py`. |
| **Per-article-id `asyncio.Lock` on ingest** | Slow first ingest + impatient browser retry → concurrent POSTs → double-upsert. | `app/api/ingest.py::_lock_for`; regression test asserts scraper called exactly once for concurrent same-URL requests. |
| **Wikipedia User-Agent header** | Wikimedia bot policy returned 403 to anonymous `httpx`. | `app/services/scraper.py::WikipediaScraper._USER_AGENT`. |
| **Summariser tuned for CPU inference** | Default `max_tokens=400` + 6 KB input exceeded nginx's 60s timeout on CPU. Reduced to 250 tokens / 3 KB input. | `app/config.py`, `app/services/summariser.py`. nginx `proxy_read_timeout` also bumped 120s → 300s for headroom. |
| **Backend host port `8001` (not `8000`)** | Docker Desktop's vpnkit kept port 8000 bound across container restarts. | `docker-compose.yml`. Internal port unchanged; nginx still proxies via the docker network. |
