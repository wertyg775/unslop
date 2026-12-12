"""Source registry and per-blog URL discovery."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

Category = Literal["engineering", "essays"]


@dataclass(frozen=True)
class SourceConfig:
    source_id: str
    author: str
    category: Category
    domain: str
    entry_url: str
    kind: Literal["sitemap", "html_index", "rss_full", "poteto_x"]
    max_posts: int = 120
    max_chunks: int = 250


SOURCES: list[SourceConfig] = [
    # --- Engineering & Systems ---
    SourceConfig(
        source_id="lethain",
        author="Will Larson",
        category="engineering",
        domain="lethain.com",
        entry_url="https://lethain.com/sitemap.xml",
        kind="sitemap",
        max_posts=140,
        max_chunks=250,
    ),
    SourceConfig(
        source_id="danluu",
        author="Dan Luu",
        category="engineering",
        domain="danluu.com",
        entry_url="https://danluu.com/",
        kind="html_index",
        max_posts=140,
        max_chunks=250,
    ),
    SourceConfig(
        source_id="antirez",
        author="Salvatore Sanfilippo",
        category="engineering",
        domain="antirez.com",
        entry_url="https://antirez.com/rss",
        kind="rss_full",
        max_posts=100,
        max_chunks=250,
    ),
    SourceConfig(
        source_id="mitchellh",
        author="Mitchell Hashimoto",
        category="engineering",
        domain="mitchellh.com",
        entry_url="https://mitchellh.com/writing",
        kind="html_index",
        max_posts=80,
        max_chunks=250,
    ),
    SourceConfig(
        source_id="jvns",
        author="Julia Evans",
        category="engineering",
        domain="jvns.ca",
        entry_url="https://jvns.ca/sitemap.xml",
        kind="sitemap",
        max_posts=180,
        max_chunks=250,
    ),
    SourceConfig(
        source_id="filippo",
        author="Filippo Valsorda",
        category="engineering",
        domain="words.filippo.io",
        entry_url="https://words.filippo.io/",
        kind="html_index",
        max_posts=130,
        max_chunks=250,
    ),
    SourceConfig(
        source_id="poteto_blog",
        author="Lauren Tan",
        category="engineering",
        domain="www.no.lol",
        entry_url="https://www.no.lol/rss.xml",
        kind="rss_full",
        max_posts=50,
        max_chunks=140,
    ),
    SourceConfig(
        source_id="poteto_x",
        author="Lauren Tan",
        category="engineering",
        domain="x.com",
        entry_url="https://poteto.fyi/sources",
        kind="poteto_x",
        max_posts=60,
        max_chunks=140,
    ),
    SourceConfig(
        source_id="rachel",
        author="Rachel by the Bay",
        category="engineering",
        domain="rachelbythebay.com",
        entry_url="https://rachelbythebay.com/w/",
        kind="html_index",
        max_posts=120,
        max_chunks=250,
    ),
    # --- Non-SWE Essays & Analysis ---
    SourceConfig(
        source_id="paulgraham",
        author="Paul Graham",
        category="essays",
        domain="paulgraham.com",
        entry_url="https://paulgraham.com/articles.html",
        kind="html_index",
        max_posts=140,
        max_chunks=250,
    ),
    SourceConfig(
        source_id="dynomight",
        author="Dynomight",
        category="essays",
        domain="dynomight.net",
        entry_url="https://dynomight.net/sitemap.xml",
        kind="sitemap",
        max_posts=140,
        max_chunks=250,
    ),
    SourceConfig(
        source_id="kalzumeus",
        author="Patrick McKenzie",
        category="essays",
        domain="www.kalzumeus.com",
        entry_url="https://www.kalzumeus.com/archive/",
        kind="html_index",
        max_posts=90,
        max_chunks=140,
    ),
    SourceConfig(
        source_id="bitsaboutmoney",
        author="Patrick McKenzie",
        category="essays",
        domain="www.bitsaboutmoney.com",
        entry_url="https://www.bitsaboutmoney.com/sitemap-posts.xml",
        kind="sitemap",
        max_posts=70,
        max_chunks=140,
    ),
]


@dataclass
class DiscoveredItem:
    url: str
    title: str | None = None
    date: str | None = None
    inline_html: str | None = None


def _evenly_sample(items: list[DiscoveredItem], limit: int) -> list[DiscoveredItem]:
    if len(items) <= limit:
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def _extract_date_from_url(url: str) -> str | None:
    m = re.search(r"/(20\d{2})/(\d{1,2})/(\d{1,2})/", url)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return None


def _is_valid_post_url(source_id: str, url: str) -> bool:
    parsed = urlparse(url)
    path = parsed.path or "/"
    low = path.lower()

    if any(low.endswith(ext) for ext in (".xml", ".rss", ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".zip", ".txt", ".json", ".css", ".js")):
        return False

    if source_id == "lethain":
        if path in ("/", "/posts/", "/about/", "/books/", "/feeds/", "/search/", "/tags/", "/categories/", "/speaking/", "/contact/"):
            return False
        if any(seg in low for seg in ("/tags/", "/categories/", "/page/", "/series/", "/authors/")):
            return False
        # Top-level single-slug essays
        parts = [p for p in path.split("/") if p]
        return len(parts) == 1

    if source_id == "danluu":
        if parsed.netloc not in ("danluu.com", "www.danluu.com"):
            return False
        if parsed.fragment:
            return False
        if path in ("/", "/about/", "/index.html", "/atom.xml"):
            return False
        parts = [p for p in path.split("/") if p]
        return len(parts) == 1 and not parts[0].startswith("p9-")

    if source_id == "mitchellh":
        return parsed.netloc == "mitchellh.com" and path.startswith("/writing/") and len(path) > len("/writing/")

    if source_id == "jvns":
        return bool(re.match(r"^/blog/20\d{2}/\d{2}/\d{2}/.+", path))

    if source_id == "filippo":
        if parsed.netloc != "words.filippo.io":
            return False
        if path in ("/", "/rss/", "/archive/", "/dispatches/", "/about/", "/talks/", "/age/", "/privacy/"):
            return False
        if any(seg in low for seg in ("/tag/", "/tags/", "/author/", "/page/", "/dispatches/")):
            return False
        parts = [p for p in path.split("/") if p]
        return len(parts) == 1

    if source_id == "rachel":
        return parsed.netloc == "rachelbythebay.com" and bool(re.match(r"^/w/20\d{2}/\d{2}/\d{2}/.+", path))

    if source_id == "paulgraham":
        if parsed.netloc not in ("paulgraham.com", "www.paulgraham.com"):
            return False
        skip = {
            "/index.html", "/articles.html", "/rss.html", "/bio.html",
            "/books.html", "/info.html", "/faq.html", "/raq.html",
            "/quo.html", "/links.html", "/ind.html", "/arc.html",
            "/bel.html", "/lisphist.html",
        }
        return low.endswith(".html") and low not in skip and "/" not in path.lstrip("/")

    if source_id == "dynomight":
        if parsed.netloc not in ("dynomight.net", "www.dynomight.net"):
            return False
        if path in ("/", "/index.html", "/about/", "/about.html", "/archive/", "/rss.xml", "/feed.xml", "/thanks.html"):
            return False
        if any(seg in low for seg in ("/tag/", "/tags/", "/page/", "/img/", "/assets/", "/css/", "/js/", "/notes/")):
            return False
        return True

    if source_id == "kalzumeus":
        return parsed.netloc in ("kalzumeus.com", "www.kalzumeus.com") and bool(re.match(r"^/20\d{2}/\d{1,2}/\d{1,2}/.+", path))

    if source_id == "bitsaboutmoney":
        return parsed.netloc in ("bitsaboutmoney.com", "www.bitsaboutmoney.com") and path.startswith("/archive/") and len(path) > len("/archive/")

    return True


def discover_source(source: SourceConfig, session: requests.Session, timeout: int = 12) -> list[DiscoveredItem]:
    """Fetch index/sitemap/RSS and return evenly sampled candidate post items."""
    resp = session.get(source.entry_url, timeout=timeout)
    resp.raise_for_status()

    items: list[DiscoveredItem] = []
    seen: set[str] = set()

    if source.kind == "rss_full":
        soup = BeautifulSoup(resp.text, "xml")
        for it in soup.find_all("item"):
            link = it.link.get_text(strip=True) if it.link else ""
            if not link or link in seen:
                continue
            seen.add(link)
            title = it.title.get_text(strip=True) if it.title else None
            date = it.pubDate.get_text(strip=True) if it.pubDate else None
            body_el = it.find("encoded") or it.description
            desc = body_el.get_text() if body_el else ""
            items.append(DiscoveredItem(url=link, title=title, date=date, inline_html=desc))
        return _evenly_sample(items, source.max_posts)

    if source.kind == "poteto_x":
        # Collect verified @poteto X article & long-post status IDs from poteto.fyi/sources and /articles
        ids: set[str] = set(re.findall(r"(?:x\.com/poteto/status/|article-)(\d{18,20})", resp.text))
        try:
            r_art = session.get("https://poteto.fyi/articles", timeout=timeout)
            if r_art.ok:
                ids.update(re.findall(r"(?:x\.com/poteto/status/|article-)(\d{18,20})", r_art.text))
        except Exception:
            pass
        for sid in sorted(ids):
            url = f"https://x.com/poteto/status/{sid}"
            items.append(DiscoveredItem(url=url))
        return _evenly_sample(items, source.max_posts)

    if source.kind == "sitemap":
        locs = re.findall(r"<loc>(.*?)</loc>", resp.text)
        for url in locs:
            url = url.strip()
            if url in seen or not _is_valid_post_url(source.source_id, url):
                continue
            seen.add(url)
            items.append(DiscoveredItem(url=url, date=_extract_date_from_url(url)))
        return _evenly_sample(items, source.max_posts)

    # html_index
    parser = "html.parser" if source.source_id == "paulgraham" else "lxml"
    soup = BeautifulSoup(resp.text, parser)
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("mailto:", "javascript:", "#")):
            continue
        full_url = urljoin(source.entry_url, href)
        # Normalize fragment away
        full_url = full_url.split("#", 1)[0]
        if full_url in seen or not _is_valid_post_url(source.source_id, full_url):
            continue
        seen.add(full_url)
        title = a.get_text(" ", strip=True) or None
        items.append(DiscoveredItem(url=full_url, title=title, date=_extract_date_from_url(full_url)))

    return _evenly_sample(items, source.max_posts)
