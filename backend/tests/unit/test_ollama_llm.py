"""Unit tests for the OllamaLLMClient HTTP adapter."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.adapters.ollama_llm import LLMError, OllamaLLMClient


@pytest.mark.asyncio
async def test_generate_happy_path():
    async with respx.mock() as mock:
        route = mock.post("http://ollama:11434/api/generate").mock(
            return_value=httpx.Response(200, json={"response": "Hello world"})
        )
        llm = OllamaLLMClient(host="http://ollama:11434", model="llama3.2:3b")
        try:
            out = await llm.generate("Say hi")
        finally:
            await llm.aclose()

    assert out == "Hello world"
    sent = route.calls[0].request
    body = sent.read().decode()
    assert "llama3.2:3b" in body
    assert "Say hi" in body
    assert '"stream": false' in body


@pytest.mark.asyncio
async def test_generate_passes_temperature_and_max_tokens():
    async with respx.mock() as mock:
        route = mock.post("http://ollama:11434/api/generate").mock(
            return_value=httpx.Response(200, json={"response": "ok"})
        )
        llm = OllamaLLMClient(host="http://ollama:11434", model="m")
        try:
            await llm.generate("p", max_tokens=256, temperature=0.7)
        finally:
            await llm.aclose()

    body = route.calls[0].request.read().decode()
    assert '"num_predict": 256' in body
    assert '"temperature": 0.7' in body


@pytest.mark.asyncio
async def test_generate_passes_system_prompt():
    async with respx.mock() as mock:
        route = mock.post("http://ollama:11434/api/generate").mock(
            return_value=httpx.Response(200, json={"response": "ok"})
        )
        llm = OllamaLLMClient(host="http://ollama:11434", model="m")
        try:
            await llm.generate("user", system="You are helpful.")
        finally:
            await llm.aclose()

    body = route.calls[0].request.read().decode()
    assert "You are helpful." in body


@pytest.mark.asyncio
async def test_generate_retries_on_transient_failure():
    async with respx.mock() as mock:
        route = mock.post("http://ollama:11434/api/generate")
        route.side_effect = [
            httpx.ConnectError("transient"),
            httpx.Response(200, json={"response": "done"}),
        ]
        llm = OllamaLLMClient(host="http://ollama:11434", model="m", max_retries=2)
        try:
            out = await llm.generate("p")
        finally:
            await llm.aclose()

    assert out == "done"
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_generate_uses_both_retries_before_giving_up():
    async with respx.mock() as mock:
        route = mock.post("http://ollama:11434/api/generate").mock(
            side_effect=httpx.ConnectError("dead")
        )
        llm = OllamaLLMClient(host="http://ollama:11434", model="m", max_retries=2)
        try:
            with pytest.raises(LLMError):
                await llm.generate("p")
        finally:
            await llm.aclose()

    # Initial attempt + 2 retries = 3 total
    assert route.call_count == 3


@pytest.mark.asyncio
async def test_generate_raises_on_empty_response():
    async with respx.mock() as mock:
        mock.post("http://ollama:11434/api/generate").mock(
            return_value=httpx.Response(200, json={"response": "   "})
        )
        llm = OllamaLLMClient(host="http://ollama:11434", model="m", max_retries=0)
        try:
            with pytest.raises(LLMError):
                await llm.generate("p")
        finally:
            await llm.aclose()


@pytest.mark.asyncio
async def test_generate_raises_on_http_error():
    async with respx.mock() as mock:
        mock.post("http://ollama:11434/api/generate").mock(
            return_value=httpx.Response(500)
        )
        llm = OllamaLLMClient(host="http://ollama:11434", model="m", max_retries=0)
        try:
            with pytest.raises(LLMError):
                await llm.generate("p")
        finally:
            await llm.aclose()
