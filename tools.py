"""Tools the Researcher agent can call + a simple source-credibility rater."""
import json
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

from docstore import get_collection

try:
    from ddgs import DDGS
except ImportError:  # older package name
    from duckduckgo_search import DDGS

MAX_PAGE_CHARS = 6000

# ───────────── Source credibility (heuristic) ─────────────
HIGH_SUFFIXES = (".gov", ".edu", ".gov.in", ".ac.in", ".nic.in", ".int", ".mil")
HIGH_DOMAINS = ("arxiv.org", "nature.com", "science.org", "ieee.org", "acm.org", "nih.gov",
                "who.int", "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
                "springer.com", "sciencedirect.com")
LOW_DOMAINS = ("reddit.com", "quora.com", "medium.com", "facebook.com", "twitter.com",
               "x.com", "pinterest.com", "tumblr.com")
LOW_SUBSTRINGS = ("blogspot.", "wordpress.com")


def _domain_match(host: str, domains) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def rate_source(url: str) -> str:
    """Return 'high' | 'medium' | 'low'. Your own docs (doc://) count as high."""
    if url.startswith("doc://"):
        return "high"
    host = (urlparse(url).hostname or "").lower()
    if host.endswith(HIGH_SUFFIXES) or _domain_match(host, HIGH_DOMAINS):
        return "high"
    if _domain_match(host, LOW_DOMAINS) or any(s in host for s in LOW_SUBSTRINGS):
        return "low"
    return "medium"

# ───────────── Tools (with in-memory caching of successful calls) ─────────────
_search_cache: dict = {}
_page_cache: dict = {}


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web. Returns a JSON list of {title, url, snippet}."""
    key = (query, max_results)
    if key in _search_cache:
        return _search_cache[key]
    try:
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=max_results))
    except Exception as exc:
        return json.dumps({"error": f"search failed: {exc}"})
    out = json.dumps(
        [{"title": h.get("title"), "url": h.get("href"), "snippet": h.get("body")} for h in hits]
    )
    if hits:
        _search_cache[key] = out
    return out


@tool
def fetch_page(url: str) -> str:
    """Download a web page and return its cleaned text (truncated)."""
    if url in _page_cache:
        return _page_cache[url]
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0 (research-assistant)"})
        resp.raise_for_status()
    except Exception as exc:
        return f"ERROR: could not fetch {url}: {exc}"
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())[:MAX_PAGE_CHARS]
    _page_cache[url] = text
    return text


@tool
def search_my_docs(query: str, k: int = 4) -> str:
    """Search the user's PRIVATE documents (PDFs/notes indexed with ingest.py).
    Returns a JSON list of {title, url, snippet}. Use for questions about the user's own material."""
    try:
        col = get_collection("my_docs")
        if col.count() == 0:
            return json.dumps({"error": "no private documents have been indexed yet"})
        res = col.query(query_texts=[query], n_results=min(k, col.count()))
    except Exception as exc:
        return json.dumps({"error": f"doc search failed: {exc}"})
    out = []
    for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
        src = (meta or {}).get("source", "document")
        out.append({"title": f"My docs: {src}", "url": f"doc://{src}", "snippet": doc})
    return json.dumps(out)


TOOLS = [web_search, fetch_page, search_my_docs]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
