"""Unit tests for the Wikipedia scraper: URL normalisation + MediaWiki parsing."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.services.scraper import (
    ArticleFetchError,
    EmptyArticle,
    InvalidWikipediaURL,
    WikipediaScraper,
    normalise_url,
)


# ---------- URL normalisation -----------------------------------------------


class TestNormaliseURL:
    def test_simple_desktop_url(self):
        canonical, host, title = normalise_url("https://en.wikipedia.org/wiki/Llama_(language_model)")
        assert canonical == "https://en.wikipedia.org/wiki/Llama_(language_model)"
        assert host == "en.wikipedia.org"
        assert title == "Llama_(language_model)"

    def test_mobile_subdomain_normalised(self):
        canonical, host, _ = normalise_url("https://en.m.wikipedia.org/wiki/Python")
        assert host == "en.wikipedia.org"
        assert canonical == "https://en.wikipedia.org/wiki/Python"

    def test_fragment_and_query_stripped(self):
        canonical, _, _ = normalise_url(
            "https://en.wikipedia.org/wiki/Python?foo=bar#History"
        )
        assert "?" not in canonical
        assert "#" not in canonical

    def test_other_language_subdomain_accepted(self):
        canonical, host, _ = normalise_url("https://de.wikipedia.org/wiki/Python")
        assert host == "de.wikipedia.org"
        assert "de.wikipedia.org" in canonical

    def test_simple_english_accepted(self):
        _, host, _ = normalise_url("https://simple.wikipedia.org/wiki/Python")
        assert host == "simple.wikipedia.org"

    def test_uppercase_host_lowercased(self):
        _, host, _ = normalise_url("https://EN.Wikipedia.ORG/wiki/Python")
        assert host == "en.wikipedia.org"

    @pytest.mark.parametrize("bad_url", [
        "",
        "not a url",
        "ftp://en.wikipedia.org/wiki/Python",
        "https://example.com/wiki/Python",
        "https://wikipedia.com/wiki/Python",
        "https://en.wikipedia.org/",
        "https://en.wikipedia.org/foo/bar",
        "https://en.wikipedia.org/wiki/",
    ])
    def test_invalid_urls_raise(self, bad_url):
        with pytest.raises(InvalidWikipediaURL):
            normalise_url(bad_url)

    def test_none_input_raises(self):
        with pytest.raises(InvalidWikipediaURL):
            normalise_url(None)  # type: ignore[arg-type]


# ---------- MediaWiki API scraping ------------------------------------------


@pytest.fixture
def scraper():
    s = WikipediaScraper(timeout_s=2.0, max_retries=1)
    yield s
    # aclose is async; tests close inside themselves where needed.


@pytest.mark.asyncio
async def test_fetch_happy_path(mediawiki_response):
    async with respx.mock(assert_all_called=True) as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json=mediawiki_response)
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            article = await scraper.fetch("https://en.wikipedia.org/wiki/Llama_(language_model)")
        finally:
            await scraper.aclose()

    assert article.title == "Llama (language model)"
    assert article.url == "https://en.wikipedia.org/wiki/Llama_(language_model)"
    assert len(article.sections) >= 3  # Architecture, Training, Releases (References stripped)
    headings = [s.heading for s in article.sections]
    assert "Architecture" in headings
    assert "Training" in headings
    assert "Releases" in headings
    assert "References" not in headings  # boilerplate stripped


@pytest.mark.asyncio
async def test_fetch_strips_reference_markers(mediawiki_response):
    """Citation markers like [1][2] in source HTML must NOT appear in chunk text
    (they would collide with our own [n] citation syntax)."""
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json=mediawiki_response)
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            article = await scraper.fetch("https://en.wikipedia.org/wiki/Llama_(language_model)")
        finally:
            await scraper.aclose()

    assert "[1]" not in article.plain_text
    assert "[2]" not in article.plain_text
    for s in article.sections:
        assert "[1]" not in s.text


@pytest.mark.asyncio
async def test_fetch_extracts_references(mediawiki_response):
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json=mediawiki_response)
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            article = await scraper.fetch("https://en.wikipedia.org/wiki/Llama_(language_model)")
        finally:
            await scraper.aclose()

    assert "https://example.com/ref1" in article.references
    assert "https://example.com/ref2" in article.references


@pytest.mark.asyncio
async def test_fetch_strips_edit_links(mediawiki_response):
    """`[edit]` links from `<span class="mw-editsection">` must be removed."""
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json=mediawiki_response)
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            article = await scraper.fetch("https://en.wikipedia.org/wiki/Llama_(language_model)")
        finally:
            await scraper.aclose()

    assert "edit]" not in article.plain_text


@pytest.mark.asyncio
async def test_fetch_404_raises_empty_article():
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(404)
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            with pytest.raises(EmptyArticle):
                await scraper.fetch("https://en.wikipedia.org/wiki/Nonexistent")
        finally:
            await scraper.aclose()


@pytest.mark.asyncio
async def test_fetch_missing_title_error_raises_empty_article():
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json={"error": {"code": "missingtitle"}})
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            with pytest.raises(EmptyArticle):
                await scraper.fetch("https://en.wikipedia.org/wiki/Nonexistent")
        finally:
            await scraper.aclose()


@pytest.mark.asyncio
async def test_fetch_api_error_raises_fetch_error():
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json={"error": {"code": "unknownerror"}})
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            with pytest.raises(ArticleFetchError):
                await scraper.fetch("https://en.wikipedia.org/wiki/X")
        finally:
            await scraper.aclose()


@pytest.mark.asyncio
async def test_fetch_empty_body_raises_empty_article():
    response = {"parse": {"title": "X", "text": "<p>Short.</p>", "sections": []}}
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json=response)
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            with pytest.raises(EmptyArticle):
                await scraper.fetch("https://en.wikipedia.org/wiki/X")
        finally:
            await scraper.aclose()


@pytest.mark.asyncio
async def test_fetch_no_parse_field_raises_fetch_error():
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json={})
        )
        scraper = WikipediaScraper(timeout_s=2.0)
        try:
            with pytest.raises(ArticleFetchError):
                await scraper.fetch("https://en.wikipedia.org/wiki/X")
        finally:
            await scraper.aclose()


@pytest.mark.asyncio
async def test_fetch_retries_on_transient_error(mediawiki_response):
    """Network error on first attempt, success on retry."""
    async with respx.mock() as mock:
        route = mock.get("https://en.wikipedia.org/w/api.php")
        route.side_effect = [
            httpx.ConnectError("transient"),
            httpx.Response(200, json=mediawiki_response),
        ]
        scraper = WikipediaScraper(timeout_s=2.0, max_retries=1)
        try:
            article = await scraper.fetch("https://en.wikipedia.org/wiki/Llama_(language_model)")
        finally:
            await scraper.aclose()

    assert article.title == "Llama (language model)"
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_fetch_gives_up_after_retries_exhausted():
    async with respx.mock() as mock:
        mock.get("https://en.wikipedia.org/w/api.php").mock(
            side_effect=httpx.ConnectError("dead")
        )
        scraper = WikipediaScraper(timeout_s=2.0, max_retries=1)
        try:
            with pytest.raises(ArticleFetchError):
                await scraper.fetch("https://en.wikipedia.org/wiki/X")
        finally:
            await scraper.aclose()


@pytest.mark.asyncio
async def test_fetch_invalid_url_raises_before_request(mediawiki_response):
    scraper = WikipediaScraper(timeout_s=2.0)
    try:
        with pytest.raises(InvalidWikipediaURL):
            await scraper.fetch("https://example.com/foo")
    finally:
        await scraper.aclose()
