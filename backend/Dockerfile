# Multi-stage build for the FastAPI backend.
# Stage 1: build wheels with full toolchain.
# Stage 2: copy them into a lean slim image.

FROM python:3.11-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install only runtime deps into a virtualenv we can copy.
# We pin versions here instead of `pip install .` so the wheel build doesn't
# need pyproject.toml or README.md inside the (backend-scoped) build context.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip && \
    pip install \
      "fastapi==0.115.0" \
      "uvicorn[standard]==0.30.6" \
      "httpx==0.27.2" \
      "pydantic==2.9.2" \
      "pydantic-settings==2.5.2" \
      "qdrant-client==1.12.0" \
      "langchain-text-splitters==0.3.0" \
      "tiktoken==0.8.0"


FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Non-root user for the runtime.
RUN groupadd -r app && useradd -r -g app app

COPY --from=builder /opt/venv /opt/venv
COPY app ./app

USER app

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://127.0.0.1:8000/api/healthz', timeout=2); exit(0 if r.status_code == 200 else 1)" \
    || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
