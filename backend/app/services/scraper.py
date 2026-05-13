"""Wikipedia scraping via the MediaWiki API (`action=parse`).

We hit the API directly rather than wrap the `wikipedia` PyPI package — see
DESIGN.md §2. The API returns structured sections which we preserve as chunk
metadata downstream.
"""

from __future__ import annotations

import asyncio
import logging
import re
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse

import httpx

from app.models.schemas import Article, Section

logger = logging.getLogger(__name__)


class InvalidWikipediaURL(ValueError):
    """Raised when a URL does not point to a Wikipedia article."""


class ArticleFetchError(RuntimeError):
    """Raised when the MediaWiki API call fails after retries."""


class EmptyArticle(ValueError):
    """Raised when an article has no readable content (disambiguation / stub)."""


_WIKI_HOST_RE = re.compile(r"^(?:[a-z-]+\.)?(?:m\.)?wikipedia\.org$", re.IGNORECASE)
_WIKI_PATH_RE = re.compile(r"^/wiki/(?P<title>[^/]+)$")


def normalise_url(raw: str) -> tuple[str, str, str]:
    """Normalise a Wikipedia URL and return ``(canonical_url, host, title)``.

    - Mobile (`en.m.wikipedia.org`) → desktop (`en.wikipedia.org`)
    - Fragment / query string stripped
    - Host lower-cased
    - Title kept percent-encoded as Wikipedia stores it

    Raises ``InvalidWikipediaURL`` if the URL is not a Wikipedia article URL.
    """
    if not raw or not isinstance(raw, str):
        raise InvalidWikipediaURL("URL is empty")

    parsed = urlparse(raw.strip())
    if parsed.scheme not in {"http", "https"}:
        raise InvalidWikipediaURL("URL must use http or https")

    host = (parsed.netloc or "").lower()
    if not _WIKI_HOST_RE.match(host):
        raise InvalidWikipediaURL("URL must be a Wikipedia article")

    # Strip the `.m.` mobile subdomain (e.g. `en.m.wikipedia.org` → `en.wikipedia.org`).
    host = host.replace(".m.wikipedia.org", ".wikipedia.org")

    path_match = _WIKI_PATH_RE.match(parsed.path)
    if not path_match:
        raise InvalidWikipediaURL("URL must be a Wikipedia article (expected /wiki/<title>)")

    title = path_match.group("title")
    canonical = f"https://{host}/wiki/{title}"
    return canonical, host, title


class WikipediaScraper:
    """Scrapes a Wikipedia article using the MediaWiki API.

    Lifecycle: holds an `httpx.AsyncClient` for connection reuse. Call
    `aclose()` on shutdown (the FastAPI lifespan does this).
    """

    # Wikimedia's user-agent policy (https://w.wiki/4wJS) requires every
    # API client to identify itself; anonymous requests get 403'd.
    _USER_AGENT = "VentureRAG/0.1 (https://github.com/venture-rag; takehome) httpx"

    def __init__(self, *, timeout_s: float = 10.0, max_retries: int = 1) -> None:
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": self._USER_AGENT, "Accept": "application/json"},
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def fetch(self, url: str) -> Article:
        """Fetch and parse a Wikipedia article. URL must already be normalised."""
        canonical, host, title = normalise_url(url)
        api_url = f"https://{host}/w/api.php"
        params = {
            "action": "parse",
            "page": unquote(title),
            "prop": "text|sections|displaytitle",
            "format": "json",
            "redirects": "1",
            "formatversion": "2",
        }

        data = await self._get_with_retry(api_url, params)

        if "error" in data:
            code = data["error"].get("code", "")
            if code in {"missingtitle", "nosuchpageid"}:
                raise EmptyArticle("Article does not exist")
            raise ArticleFetchError(f"MediaWiki API error: {code}")

        parse = data.get("parse")
        if not parse:
            raise ArticleFetchError("MediaWiki API returned no parse data")

        display_title = parse.get("displaytitle") or parse.get("title") or unquote(title)
        display_title = _strip_html(display_title).strip()

        html = parse.get("text", "")
        if isinstance(html, dict):  # formatversion=1 wraps in `{"*": "..."}`
            html = html.get("*", "")

        sections_meta = parse.get("sections", [])
        article_sections = _split_into_sections(html, sections_meta)

        plain_text = "\n\n".join(
            f"{s.heading}\n{s.text}" if s.heading else s.text for s in article_sections
        ).strip()

        if not plain_text or len(plain_text) < 100:
            raise EmptyArticle("Article has no readable content")

        references = _extract_references(html)

        logger.info(
            "article_scraped",
            extra={
                "url": canonical,
                "title": display_title,
                "section_count": len(article_sections),
                "text_chars": len(plain_text),
            },
        )

        return Article(
            title=display_title,
            url=canonical,
            sections=article_sections,
            plain_text=plain_text,
            references=references,
        )

    async def _get_with_retry(self, url: str, params: dict) -> dict:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                r = await self._client.get(url, params=params)
                if r.status_code == 404:
                    raise EmptyArticle("Article not found (HTTP 404)")
                r.raise_for_status()
                return r.json()
            except EmptyArticle:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(0.2 * (attempt + 1))
        raise ArticleFetchError(f"MediaWiki API unreachable: {last_exc}") from last_exc


# ---------- HTML parsing helpers --------------------------------------------


class _TextExtractor(HTMLParser):
    """Strip HTML to plain text while preserving paragraph breaks.

    Drops `<sup class="reference">` (citation markers like [1][2]) so they
    don't collide with our own [n] citation syntax downstream. Also drops
    `<style>`, `<script>`, edit links, and table-of-contents nodes.
    """

    _BLOCK_TAGS = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6"}
    _SKIP_TAGS = {"style", "script", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        # Stack of tag-level skip reasons so each closing tag knows what to undo.
        self._tag_stack: list[tuple[str, str]] = []  # (tag, reason)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        cls = (attrs_dict.get("class") or "").lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            self._tag_stack.append((tag, "skip"))
            return
        # Citation markers (sup or span with class="reference"), edit links
        # (span.mw-editsection), and ToC nodes (span.toc) all get fully dropped.
        if tag in {"sup", "span"} and (
            "reference" in cls or "mw-editsection" in cls or "toc" in cls
        ):
            self._skip_depth += 1
            self._tag_stack.append((tag, "skip"))
            return
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")
        self._tag_stack.append((tag, "passthrough"))

    def handle_endtag(self, tag: str) -> None:
        # Pop the most recent matching tag from the stack and undo its effect.
        for i in range(len(self._tag_stack) - 1, -1, -1):
            stacked_tag, reason = self._tag_stack[i]
            if stacked_tag != tag:
                continue
            self._tag_stack.pop(i)
            if reason == "skip":
                self._skip_depth = max(0, self._skip_depth - 1)
            if tag in self._BLOCK_TAGS:
                self._parts.append("\n")
            return
        # Unmatched closing tag — still emit a newline if block-level.
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        self._parts.append(data)

    def text(self) -> str:
        joined = "".join(self._parts)
        # Collapse runs of whitespace, but keep paragraph breaks (double newline).
        joined = re.sub(r"[ \t]+", " ", joined)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()


def _strip_html(s: str) -> str:
    p = _TextExtractor()
    p.feed(s)
    return p.text()


def _split_into_sections(html: str, sections_meta: list[dict]) -> list[Section]:
    """Split the article HTML into sections by headings.

    Strategy: convert the whole HTML to plain text, then split on lines that
    match section headings. The MediaWiki `sections` metadata gives us the
    canonical ordered list of headings to look for.
    """
    text = _strip_html(html)
    if not text:
        return []

    headings = [s.get("line", "").strip() for s in sections_meta if s.get("line")]
    headings = [_strip_html(h).strip() for h in headings if h]

    if not headings:
        return [Section(heading="", text=text)]

    sections: list[Section] = []
    remaining = text
    # Lead section = everything before the first heading.
    first_h = headings[0]
    idx = remaining.find(first_h)
    if idx > 0:
        lead = remaining[:idx].strip()
        if lead:
            sections.append(Section(heading="", text=lead))
        remaining = remaining[idx:]

    # Walk the remaining headings in order.
    for i, h in enumerate(headings):
        # Find the start of this heading in the remaining text.
        h_idx = remaining.find(h)
        if h_idx < 0:
            continue
        next_h = headings[i + 1] if i + 1 < len(headings) else None
        end_idx = remaining.find(next_h, h_idx + len(h)) if next_h else len(remaining)
        if end_idx < 0:
            end_idx = len(remaining)
        body = remaining[h_idx + len(h) : end_idx].strip()
        if body:
            sections.append(Section(heading=h, text=body))
        remaining = remaining[end_idx:]

    # Skip "References", "External links", "See also", "Notes" — boilerplate.
    boilerplate = {"references", "external links", "see also", "notes", "bibliography"}
    sections = [s for s in sections if s.heading.lower() not in boilerplate]
    return sections


_REF_LINK_RE = re.compile(r'<a[^>]+href="([^"]+)"[^>]*class="external[^"]*"', re.IGNORECASE)


def _extract_references(html: str) -> list[str]:
    """Best-effort: collect external links cited as references. Capped at 20."""
    if not html:
        return []
    return list(dict.fromkeys(_REF_LINK_RE.findall(html)))[:20]
