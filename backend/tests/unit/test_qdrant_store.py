"""Unit tests for the QdrantStore wrapper — mocks the AsyncQdrantClient."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.adapters.qdrant_store import QdrantStore, _to_point_id
from app.models.schemas import ChunkRecord


@pytest.fixture
def store_with_mock_client(monkeypatch):
    """A QdrantStore whose underlying AsyncQdrantClient is fully mocked."""
    mock_client = AsyncMock()
    mock_client.close = AsyncMock()

    def fake_init(self, *, host, port=6333):
        self._client = mock_client
        self._host = host
        self._port = port

    monkeypatch.setattr(QdrantStore, "__init__", fake_init)
    store = QdrantStore(host="test-host")
    return store, mock_client


@pytest.mark.asyncio
async def test_ensure_collection_creates_when_missing(store_with_mock_client):
    store, mock_client = store_with_mock_client
    mock_client.get_collection.side_effect = Exception("not found")
    mock_client.create_collection = AsyncMock()

    await store.ensure_collection("article_abc", dim=768)

    mock_client.create_collection.assert_awaited_once()
    kwargs = mock_client.create_collection.await_args.kwargs
    assert kwargs["collection_name"] == "article_abc"
    assert kwargs["vectors_config"].size == 768


@pytest.mark.asyncio
async def test_ensure_collection_idempotent_when_present(store_with_mock_client):
    """Calling ensure_collection on an existing collection with the same dim must not recreate."""
    store, mock_client = store_with_mock_client
    info = SimpleNamespace(config=SimpleNamespace(
        params=SimpleNamespace(vectors=SimpleNamespace(size=768))
    ))
    mock_client.get_collection.return_value = info
    mock_client.create_collection = AsyncMock()

    await store.ensure_collection("article_abc", dim=768)

    mock_client.create_collection.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_collection_raises_on_dim_mismatch(store_with_mock_client):
    store, mock_client = store_with_mock_client
    info = SimpleNamespace(config=SimpleNamespace(
        params=SimpleNamespace(vectors=SimpleNamespace(size=384))
    ))
    mock_client.get_collection.return_value = info

    with pytest.raises(ValueError, match="dim"):
        await store.ensure_collection("article_abc", dim=768)


@pytest.mark.asyncio
async def test_collection_has_points_true(store_with_mock_client):
    store, mock_client = store_with_mock_client
    mock_client.get_collection.return_value = SimpleNamespace(points_count=5)
    assert await store.collection_has_points("article_abc") is True


@pytest.mark.asyncio
async def test_collection_has_points_false_when_zero(store_with_mock_client):
    store, mock_client = store_with_mock_client
    mock_client.get_collection.return_value = SimpleNamespace(points_count=0)
    assert await store.collection_has_points("article_abc") is False


@pytest.mark.asyncio
async def test_collection_has_points_false_when_missing(store_with_mock_client):
    store, mock_client = store_with_mock_client
    mock_client.get_collection.side_effect = Exception("not found")
    assert await store.collection_has_points("article_abc") is False


@pytest.mark.asyncio
async def test_upsert_sends_points(store_with_mock_client):
    store, mock_client = store_with_mock_client
    mock_client.upsert = AsyncMock()

    items = [
        ChunkRecord(
            id="chunk-0", text="Llama uses RMSNorm.", section="Architecture",
            index=0, url="https://en.wikipedia.org/wiki/Llama", vector=[0.1, 0.2],
        ),
        ChunkRecord(
            id="chunk-1", text="Trained on tokens.", section="Training",
            index=1, url="https://en.wikipedia.org/wiki/Llama", vector=[0.3, 0.4],
        ),
    ]
    await store.upsert("article_abc", items)

    mock_client.upsert.assert_awaited_once()
    call_kwargs = mock_client.upsert.await_args.kwargs
    assert call_kwargs["collection_name"] == "article_abc"
    assert len(call_kwargs["points"]) == 2
    payload0 = call_kwargs["points"][0].payload
    assert payload0["text"] == "Llama uses RMSNorm."
    assert payload0["section"] == "Architecture"


@pytest.mark.asyncio
async def test_upsert_empty_is_noop(store_with_mock_client):
    store, mock_client = store_with_mock_client
    mock_client.upsert = AsyncMock()
    await store.upsert("article_abc", [])
    mock_client.upsert.assert_not_called()


@pytest.mark.asyncio
async def test_search_maps_results_to_scored_chunks(store_with_mock_client):
    store, mock_client = store_with_mock_client
    mock_hit = MagicMock()
    mock_hit.payload = {
        "text": "Llama uses RMSNorm.",
        "section": "Architecture",
        "index": 0,
        "url": "https://en.wikipedia.org/wiki/Llama",
    }
    mock_hit.score = 0.92
    mock_client.search = AsyncMock(return_value=[mock_hit])

    hits = await store.search("article_abc", [0.1, 0.2], k=4, score_threshold=0.35)

    assert len(hits) == 1
    assert hits[0].text == "Llama uses RMSNorm."
    assert hits[0].score == 0.92
    mock_client.search.assert_awaited_once()
    kwargs = mock_client.search.await_args.kwargs
    assert kwargs["limit"] == 4
    assert kwargs["score_threshold"] == 0.35


def test_to_point_id_is_deterministic():
    assert _to_point_id("abc") == _to_point_id("abc")
    assert _to_point_id("abc") != _to_point_id("xyz")
    # Must be a non-negative int (Qdrant requires u64).
    assert _to_point_id("abc") >= 0
