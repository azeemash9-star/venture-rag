"""Deterministic article / collection ID derivation.

Using SHA256(normalised_url)[:16] is what makes re-ingest of the same URL
idempotent — see DESIGN.md §4.1.
"""

from __future__ import annotations

import hashlib


COLLECTION_PREFIX = "article_"


def article_id_for(normalised_url: str) -> str:
    """Compute the deterministic article / collection ID for a normalised URL."""
    digest = hashlib.sha256(normalised_url.encode("utf-8")).hexdigest()
    return f"{COLLECTION_PREFIX}{digest[:16]}"
