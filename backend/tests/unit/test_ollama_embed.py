"""Unit tests for the OllamaEmbedder HTTP adapter."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.adapters.ollama_embed import EmbeddingError, OllamaEmbedder


@pytest.mark.asyncio
async def test_embed_single_text():
    async with respx.mock() as mock:
        mock.post("http://ollama:11434/api/embeddings").mock(
            return_value=httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3]})
        )
        embedder = OllamaEmbedder(host="http://ollama:11434", model="test-model")
        try:
            vectors = await embedder.embed(["hello"])
        finally:
            await embedder.aclose()

    assert vectors == [[0.1, 0.2, 0.3]]


@pytest.mark.asyncio
async def test_embed_empty_input_short_circuits():
    embedder = OllamaEmbedder(host="http://ollama:11434", model="test-model")
    try:
        result = await embedder.embed([])
    finally:
        await embedder.aclose()
    assert result == []


@pytest.mark.asyncio
async def test_embed_caches_dim_after_first_call():
    async with respx.mock() as mock:
        mock.post("http://ollama:11434/api/embeddings").mock(
            return_value=httpx.Response(200, json={"embedding": [0.0] * 768})
        )
        embedder = OllamaEmbedder(host="http://ollama:11434", model="dim-test")
        try:
            await embedder.embed(["x"])
            assert embedder.dim == 768
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
async def test_embed_batches_more_than_batch_size():
    """More than BATCH_SIZE texts should still all be embedded."""
    async with respx.mock() as mock:
        mock.post("http://ollama:11434/api/embeddings").mock(
            return_value=httpx.Response(200, json={"embedding": [0.1, 0.2]})
        )
        embedder = OllamaEmbedder(host="http://ollama:11434", model="test-model")
        try:
            count = OllamaEmbedder.BATCH_SIZE + 5
            vectors = await embedder.embed([f"text-{i}" for i in range(count)])
        finally:
            await embedder.aclose()

    assert len(vectors) == count


@pytest.mark.asyncio
async def test_embed_retries_on_transient_error():
    async with respx.mock() as mock:
        route = mock.post("http://ollama:11434/api/embeddings")
        route.side_effect = [
            httpx.ConnectError("transient"),
            httpx.Response(200, json={"embedding": [0.5, 0.5]}),
        ]
        embedder = OllamaEmbedder(
            host="http://ollama:11434", model="test", max_retries=1
        )
        try:
            vectors = await embedder.embed(["x"])
        finally:
            await embedder.aclose()

    assert vectors == [[0.5, 0.5]]
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_embed_gives_up_after_retries():
    async with respx.mock() as mock:
        mock.post("http://ollama:11434/api/embeddings").mock(
            side_effect=httpx.ConnectError("dead")
        )
        embedder = OllamaEmbedder(
            host="http://ollama:11434", model="test", max_retries=1
        )
        try:
            with pytest.raises(EmbeddingError):
                await embedder.embed(["x"])
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
async def test_embed_raises_when_response_has_no_embedding():
    async with respx.mock() as mock:
        mock.post("http://ollama:11434/api/embeddings").mock(
            return_value=httpx.Response(200, json={"not_embedding": []})
        )
        embedder = OllamaEmbedder(
            host="http://ollama:11434", model="test", max_retries=0
        )
        try:
            with pytest.raises(EmbeddingError):
                await embedder.embed(["x"])
        finally:
            await embedder.aclose()


@pytest.mark.asyncio
async def test_embed_raises_on_http_500():
    async with respx.mock() as mock:
        mock.post("http://ollama:11434/api/embeddings").mock(
            return_value=httpx.Response(500)
        )
        embedder = OllamaEmbedder(
            host="http://ollama:11434", model="test", max_retries=0
        )
        try:
            with pytest.raises(EmbeddingError):
                await embedder.embed(["x"])
        finally:
            await embedder.aclose()


def test_default_dim_before_any_call():
    embedder = OllamaEmbedder(host="http://ollama:11434", model="unseen-model")
    assert embedder.dim == 768
