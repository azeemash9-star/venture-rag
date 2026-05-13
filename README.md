# Venture RAG — Containerised RAG Chat over a Wikipedia Article

Paste a Wikipedia URL → get a summary → ask grounded questions about the article.
Local LLM (via Ollama). Local embeddings. Qdrant vector store. Inline `[n]`
citations validated post-generation so the LLM cannot hallucinate them.

This is a take-home submission for VentureDive. The brief, my interpretation of
it, and every architectural decision behind the build are written up in:
- [REQUIREMENTS.md](REQUIREMENTS.md) — what the app does
- [DESIGN.md](DESIGN.md) — how it does it (architecture + tradeoffs)
- [TASKS.md](TASKS.md) — execution log mirroring the commits
- [NOTES.md](NOTES.md) — what the AI got wrong, what I'd add with two more days
- [docs/adr/0001-stack-choices.md](docs/adr/0001-stack-choices.md) — single-file ADR

---

## Reviewer Quickstart

### Prerequisites

- **Docker Desktop** (with `docker compose`)
- **Ollama** installed locally — https://ollama.com/download

### 1. Pull models (~3 GB, one-time)

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### 2. Configure

```bash
cp .env.example .env
```

(No edits required for Mode A on macOS / Windows. Linux users — see
[Mode A on Linux](#mode-a-on-linux) below.)

### 3. Run

```bash
docker compose up --build
```

### 4. Open

http://localhost:5173

### Demo article

```
https://en.wikipedia.org/wiki/Llama_(language_model)
```

Try these three questions to see all behaviours:
1. **"What datasets was Llama trained on?"** — factual, retrieval-heavy, expect `[n]` citations.
2. **"How many parameters does Llama 3 have?"** — single-fact, citation-anchored.
3. **"What is the capital of France?"** — must trigger refusal *(I don't see that in the article)* and **not call the LLM**.

---

## Run Modes

The brief permits "clear, documented instructions for connecting to a host-side
Ollama" (§3.5). I default to that path because it gives the reviewer a working
app in ~30 seconds instead of waiting for a 3 GB model pull during `docker compose up`.

### Mode A — Host Ollama (default, recommended)

This is what the Reviewer Quickstart above does. Ollama runs natively on the
host; only Qdrant + backend + frontend run in containers.

#### Mode A on Linux

The backend container reaches host Ollama via `host.docker.internal`. Compose
already maps this to `host-gateway`, so it works out of the box. If you've
configured Ollama to bind to `127.0.0.1` only, set:
```bash
OLLAMA_HOST=0.0.0.0 ollama serve
```
in another terminal first.

### Mode B — Containerised Ollama (fallback)

If you prefer not to install Ollama natively:

```bash
docker compose --profile with-ollama up --build
```

This adds two services: `ollama` (running the LLM) and `ollama-pull` (a
one-shot init container that pulls the two models on first boot). First run
takes ~5 minutes for the model pull; subsequent runs are fast.

---

## What this project demonstrates

The brief weights AI-assisted workflow at 25% and explicitly looks for
abstractions that allow swapping the LLM and vector store. This build:

- **Grounds answers strictly in retrieved chunks** — four tested invariants,
  see [DESIGN.md §3 Grounding Guarantees](DESIGN.md#3-grounding-guarantees).
- **Validates citations post-generation** — if the LLM emits `[5]` when only
  4 chunks were retrieved, `[5]` is stripped from the answer and not returned
  in the citation list. This is the single most important grounding guarantee
  and has dedicated tests in `backend/tests/unit/test_rag.py::TestCitationValidator`.
- **Refuses cleanly when retrieval is empty** — `RagEngine.ask` short-circuits
  to the refusal string *without calling the LLM*. Asserted in
  `test_rag.py::test_refusal_when_no_hits_does_not_call_llm`.
- **Idempotent ingest** — re-ingesting the same URL skips scraping, embedding,
  and summarisation. `article_id = "article_" + sha256(normalised_url)[:16]`.
- **Uses the MediaWiki API directly** (not the `wikipedia` PyPI package) for
  structure preservation and testability.
- **Three Protocol-based abstractions** (`LLMClient`, `Embedder`, `VectorStore`)
  in `app/adapters/protocols.py`. Concrete adapters can be swapped without
  touching service code.

---

## Architecture (one diagram)

```
   Browser ─► nginx ─► FastAPI ─► services/ ─► protocols ─► adapters/
                                                   │
                                                   ├─► Ollama (host or container)
                                                   └─► Qdrant (container)
                                                       └─► MediaWiki API (external)
```

Full architecture, data flows, sequence diagrams, prompt templates, and the
"considered & rejected" tradeoff log are in [DESIGN.md](DESIGN.md).

---

## Running the tests

### Backend (Python 3.11)

```bash
cd backend
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # Windows
# . .venv/bin/activate && pip install -e ".[dev]"   # macOS / Linux

# Unit + eval tests (deterministic, no Docker needed)
pytest tests/unit tests/evals --cov=app --cov-report=term

# Integration test (requires Docker — spins up real Qdrant via testcontainers)
pytest tests/integration -m integration
```

Current results:
- **111** unit + eval tests pass
- **1** integration test passes against real Qdrant (testcontainers)
- **93.35%** line coverage (target: 85%)
- HTML coverage report at [`docs/coverage/index.html`](docs/coverage/index.html)

### Frontend (Node 20)

```bash
cd frontend
npm install
npm test            # 26 tests
npm run test:coverage   # 98.96% line coverage (target: 75%)
```

### Inside the running compose stack

```bash
docker compose run --rm backend pytest tests/unit tests/evals
```

---

## Configuration

All configuration is via `.env` (copy from `.env.example`). No secrets — only
infrastructure values:

| Variable | Default | Notes |
|----------|---------|-------|
| `OLLAMA_HOST` | `http://host.docker.internal:11434` | Set to `http://ollama:11434` for Mode B. |
| `CHAT_MODEL` | `llama3.2:3b` | Any Ollama-served LLM. |
| `EMBED_MODEL` | `nomic-embed-text` | 768-dim. |
| `QDRANT_HOST` | `qdrant` | Service name in compose. |
| `QDRANT_PORT` | `6333` | |
| `RETRIEVAL_K` | `4` | Top-k chunks retrieved per question. |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.35` | Below this → refusal, no LLM call. |
| `CHAT_MAX_TOKENS` | `512` | |
| `SUMMARY_MAX_TOKENS` | `400` | |
| `HISTORY_WINDOW` | `4` | Chat history truncation. |
| `LOG_LEVEL` | `INFO` | |

---

## Project Layout

```
venture/
├─ REQUIREMENTS.md      # functional + non-functional reqs, in/out scope
├─ DESIGN.md            # architecture, tradeoffs, grounding guarantees, prompts
├─ TASKS.md             # 28-step execution log
├─ NOTES.md             # AI mistakes corrected, "with another two days" backlog
├─ README.md            # this file
├─ docker-compose.yml
├─ .env.example
├─ docs/
│  ├─ adr/0001-stack-choices.md
│  ├─ coverage/         # backend HTML coverage report
│  ├─ coverage-frontend/  # frontend HTML coverage report
│  └─ screenshots/      # demo evidence
├─ backend/
│  ├─ Dockerfile
│  ├─ pyproject.toml
│  └─ app/
│     ├─ api/           # FastAPI routes (thin)
│     ├─ services/      # business logic — RagEngine, Scraper, Chunker, Summariser, prompts
│     ├─ adapters/      # LLM/Embedder/VectorStore protocols + concrete impls
│     └─ models/        # pydantic schemas
└─ frontend/
   ├─ Dockerfile
   ├─ nginx.conf
   ├─ package.json
   └─ src/
      ├─ App.tsx
      ├─ api/client.ts
      ├─ components/    # UrlForm, Summary, ChatBox, SourcePanel
      └─ __tests__/
```

---

## Troubleshooting

**`docker compose up` says backend is unhealthy.**
The healthcheck probes `/api/healthz`, which itself probes Ollama and Qdrant.
Hit the endpoint directly to see which dependency is down:
```bash
curl http://localhost:8001/api/healthz
```

**Mode A: backend can't reach Ollama on Windows / macOS.**
Make sure Ollama is running (`ollama serve` in another terminal, or the menu-bar
app). Test from inside the container:
```bash
docker compose exec backend python -c "import httpx; print(httpx.get('http://host.docker.internal:11434/api/tags').status_code)"
```

**Mode B: ollama-pull keeps re-pulling models.**
The `ollama_models` named volume persists across runs. If you've changed it,
remove it: `docker compose down -v` (warning: also wipes Qdrant data).

**First chat takes 30+ seconds.**
Expected. The 3B model is loading into memory on the first request after Ollama
starts. Subsequent requests are much faster.

**A specific Wikipedia URL says "Article has no readable content".**
Disambiguation pages and very short stubs are intentionally rejected (FR-2).
The scraper requires at least 100 characters of plain-text content.

---

## Honest Limitations

These are documented in detail in [NOTES.md](NOTES.md):

- llama3.2:3b is a 3B-parameter model. Answers are correct when grounded but
  phrasing can be awkward. The brief explicitly accepts 3B-class — see DESIGN.md.
- The in-memory `article_id → metadata` map is lost on backend restart.
  Re-ingesting the same URL rebuilds the summary cheaply (embeddings stay in
  Qdrant via idempotency). Production would use Redis or SQLite.
- Retrieval is dense-only. A reranker or hybrid (BM25 + dense) would help on
  long articles with rare proper nouns; tracked as 2-more-days work.
- Chat responses are not streamed. One-shot full responses are easier to test.

---

## Author honesty about AI usage

I drove the planning end-to-end — [REQUIREMENTS.md](REQUIREMENTS.md),
[DESIGN.md](DESIGN.md), and [TASKS.md](TASKS.md) reflect decisions I made
about scope, architecture, and sequencing before any code was written. The
AI was a pair, not the driver: it scaffolded most of the boilerplate and
first-draft tests, while the architecture choices, prompt design, grounding
guarantees, and the bug fixes documented in
[NOTES.md](NOTES.md#what-the-ai-got-wrong-corrected-during-execution) are
mine.

Every claim about what was done by hand vs. by AI is logged in
[TASKS.md](TASKS.md) under the **Mode** column (✋ / AI / ✋ + AI). The
specific bugs the AI introduced during this build — and how I caught and
fixed each — are in
[NOTES.md](NOTES.md#what-the-ai-got-wrong-corrected-during-execution).
They were caught by tests, not noticed by reading.
