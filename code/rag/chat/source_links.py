"""Extractie van bron-URL's uit kennisbank-metadata en -tekst."""
from __future__ import annotations

import re

_TRAILING_PUNCT = re.compile(r"[.,;:!?)]+$")

# Volledige URL met protocol (http of https)
_SCHEME_URL_RE = re.compile(r"https?://[^\s\)\]\"\'\>,]+", re.IGNORECASE)

# www.example.nl/pad (zonder protocol)
_WWW_URL_RE = re.compile(r"www\.[^\s\)\]\"\'\>,]+", re.IGNORECASE)

# domein.tld/pad zonder protocol (niet als deel van https://…)
_BARE_DOMAIN_URL_RE = re.compile(
    r"(?<![/\w@.:])"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:nl|com|org|eu|gov|net|info|pdf|aspx?)(?:/[^\s\)\]\"\'\>,]*)?",
    re.IGNORECASE,
)


def normalize_url(url: str) -> str:
    return _TRAILING_PUNCT.sub("", url.strip())


def ensure_clickable_url(url: str) -> str:
    u = normalize_url(url)
    if not u:
        return u
    lower = u.lower()
    if lower.startswith("http://") or lower.startswith("https://"):
        return u
    if lower.startswith("www."):
        return f"https://{u}"
    return f"https://{u}"


def extract_urls_from_text(text: str) -> list[str]:
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []

    def _add(raw: str) -> None:
        url = ensure_clickable_url(raw)
        if url and url not in seen:
            seen.add(url)
            out.append(url)

    for pattern in (_SCHEME_URL_RE, _WWW_URL_RE, _BARE_DOMAIN_URL_RE):
        for match in pattern.finditer(text):
            _add(match.group(0))

    return out


def links_from_metadata(metadata: dict) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []

    for key in ("link_1", "link_2", "link_3"):
        raw = metadata.get(key)
        if raw and str(raw).strip():
            url = ensure_clickable_url(str(raw))
            if url not in seen:
                seen.add(url)
                out.append(url)

    for url in extract_urls_from_text(str(metadata.get("antwoord") or "")):
        if url not in seen:
            seen.add(url)
            out.append(url)

    return out


def merge_reference_links(*url_lists: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for urls in url_lists:
        for url in urls:
            u = ensure_clickable_url(url)
            if u and u not in seen:
                seen.add(u)
                out.append(u)
    return out
