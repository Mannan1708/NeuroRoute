"""Shared helper utilities for NeuroRoute Lite."""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone
from typing import Iterable, List


def generate_query_id() -> str:
    """Generate a short unique query identifier."""
    return f"qr_{uuid.uuid4().hex[:12]}"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_text(text: str) -> str:
    """Normalize whitespace and strip control characters."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def estimate_tokens(text: str) -> int:
    """Estimate token count heuristically (~4 chars/token) when provider omits usage."""
    if not text:
        return 0
    return max(1, int(round(len(text) / 4.0)))


def content_hash(data: bytes) -> str:
    """Compute SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def tokenize_words(text: str) -> List[str]:
    """Extract lowercase alphanumeric word tokens."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def jaccard_similarity(tokens_a: Iterable[str], tokens_b: Iterable[str]) -> float:
    """Compute Jaccard similarity between two token sets."""
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)
