import base64
import datetime
import html
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Dict, List, Optional

import feedparser
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

MODEL = "gemini-3.5-flash-lite"
USER_AGENT = "DailyBriefingBot/2.0 (+https://github.com/; personal RSS reader)"
FEED_TIMEOUT = 15
ARTICLE_TIMEOUT = 10
MAX_PER_FEED = 8
MAX_TOTAL_ITEMS = 350
OUTPUT_HTML = "daily_briefing.html"
ARTICLES_DIR = "articles"

TABS: Dict[str, Dict] = {
    "Gaming": {
        "max_items": 40,
        "curated_count": 10,
        "feeds": [
            ("Eurogamer", "https://www.eurogamer.net/feed"),
            ("PC Gamer", "https://www.pcgamer.com/rss/"),
            ("Rock Paper Shotgun", "https://www.rockpapershotgun.com/feed/"),
            ("Kotaku", "https://kotaku.com/feed"),
            ("GamingOnLinux", "https://www.gamingonlinux.com/article_rss.php"),
        ],
    },
    "UK": {
        "max_items": 40,
        "curated_count": 10,
        "feeds": [
            ("BBC News UK", "https://feeds.bbci.co.uk/news/uk/rss.xml"),
            ("BBC Scotland", "https://feeds.bbci.co.uk/news/scotland/rss.xml"),
            ("Sky News UK", "https://feeds.skynews.com/feeds/rss/uk.xml"),
            ("The Independent", "https://www.independent.co.uk/rss"),
        ],
    },
    "US": {
        "max_items": 40,
        "curated_count": 10,
        "feeds": [
            ("NPR Top Stories", "https://feeds.npr.org/1001/rss.xml"),
            ("PBS NewsHour", "https://www.pbs.org/newshour/feeds/rss/headlines"),
            ("Vox", "https://www.vox.com/rss/index.xml"),
            ("NBC News", "https://feeds.nbcnews.com/nbcnews/public/news"),
        ],
    },
    "Philosophy": {
        "max_items": 45,
        "curated_count": 10,
        "feeds": [
            ("Daily Philosophy", "https://daily-philosophy.com/index.xml"),
            ("Philosophy Now", "https://philosophynow.org/rss"),
            ("1000-Word Philosophy", "https://1000wordphilosophy.com/feed/"),
            ("Existential Comics", "https://existentialcomics.com/rss.xml"),
            ("Quotes of the Day", "https://www.quotationspage.com/data/qotd.rss"),
            ("r/Stoicism", "https://www.reddit.com/r/Stoicism/.rss"),
        ],
    },
    "Gossip": {
        "max_items": 40,
        "curated_count": 10,
        "feeds": [
            ("Page Six", "https://pagesix.com/feed/"),
            ("Mirror 3am", "https://www.mirror.co.uk/3am/?service=rss"),
            ("Metro Showbiz", "https://metro.co.uk/entertainment/showbiz/feed/"),
            ("Evening Standard Showbiz", "https://www.standard.co.uk/showbiz/rss"),
        ],
    },
    "Art": {
        "max_items": 40,
        "curated_count": 10,
        "feeds": [
            ("Colossal", "https://www.thisiscolossal.com/feed/"),
            ("ARTnews", "https://www.artnews.com/feed/"),
            ("Artnet News", "https://news.artnet.com/feed"),
            ("The Art Newspaper", "https://www.theartnewspaper.com/rss.xml"),
        ],
    },
    "Music": {
        "max_items": 48,
        "curated_count": 10,
        "feeds": [
            ("Slipped Disc", "https://slippedisc.com/feed/"),
            ("Classics Today", "https://www.classicstoday.com/feed/"),
            ("Naxos Blog", "https://blog.naxos.com/feed/"),
            ("LouderSound", "https://www.loudersound.com/feeds.xml"),
            ("Loudwire", "https://loudwire.com/feed/"),
            ("Ultimate Classic Rock", "https://ultimateclassicrock.com/feed/"),
        ],
    },
}


class BriefingItem(BaseModel):
    title: str = Field(description="Concise, clear headline for the item.")
    source: str = Field(description="Name of the publication or feed.")
    url: str = Field(description="Exact original URL from the feed input.")
    priority: str = Field(description="Priority tier: P1, P2, P3, or P4.")
    category: str = Field(description="Short 1-2 word topic tag relevant to the tab.")
    synopsis: str = Field(description="Crisp 2-3 sentence summary of why this matters.")
    notes: List[str] = Field(description="2-3 concise bullet points with key facts, quotes, or takeaways.")


class TabBriefing(BaseModel):
    tab_summary: str = Field(description="One-sentence executive overview of today's tab.")
    items: List[BriefingItem] = Field(description="Curated, deduplicated list of top stories.")


class ReadableTextParser(HTMLParser):
    SKIP_TAGS = {
        "script", "style", "nav", "header", "footer", "aside",
        "form", "noscript", "svg", "iframe", "button", "select",
        "option", "textarea", "canvas", "menu", "figure",
    }
    BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "blockquote", "li"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._active_tag: Optional[str] = None
        self._buffer: List[str] = []
        self.blocks: List[tuple] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag in self.BLOCK_TAGS:
            self._flush()
            self._active_tag = tag

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tag == self._active_tag:
            self._flush()
            self._active_tag = None

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not self._active_tag:
            return
        self._buffer.append(data)

    def _flush(self) -> None:
        if not self._active_tag or not self._buffer:
            self._buffer = []
            return
        text = re.sub(r"\s+", " ", "".join(self._buffer)).strip()
        self._buffer = []
        if len(text) < 25 and self._active_tag == "p":
            return
        if len(text) < 4:
            return
        self.blocks.append((self._active_tag, text))


def strip_html(raw: str) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", raw)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def fetch_url(url: str, timeout: int = FEED_TIMEOUT) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/html;q=0.9, */*;q=0.8",
            "Accept-Language": "en-GB,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_tab_entries(tab_name: str, tab_cfg: Dict) -> List[Dict]:
    entries: List[Dict] = []
    seen_urls = set()
    max_items = min(tab_cfg.get("max_items", 40), MAX_TOTAL_ITEMS)

    for source_name, feed_url in tab_cfg.get("feeds", []):
        try:
            raw_bytes = fetch_url(feed_url, timeout=FEED_TIMEOUT)
            parsed = feedparser.parse(raw_bytes)
            feed_entries = parsed.entries[:MAX_PER_FEED]
            added = 0
            for entry in feed_entries:
                link = (entry.get("link") or "").strip()
                title = strip_html(entry.get("title") or "")
                if not link or not title or link in seen_urls:
                    continue
                seen_urls.add(link)
                summary_raw = (
                    entry.get("summary")
                    or entry.get("description")
                    or ""
                )
                summary = strip_html(summary_raw)[:450]
                published = (
                    entry.get("published")
                    or entry.get("updated")
                    or ""
                )
                entries.append(
                    {
                        "source": source_name,
                        "title": title,
                        "url": link,
                        "summary": summary,
                        "published": published,
                    }
                )
                added += 1
            print(f"[ok] {tab_name} / {source_name}: {added} items")
        except Exception as exc:
            print(f"[skip] {tab_name} / {source_name} ({feed_url}): {exc}")

    return entries[:max_items]


def normalize_priority(value: str) -> str:
    clean = (value or "").strip().upper()
    if clean in {"P1", "P2", "P3", "P4"}:
        return clean
    return "P3"


def generate_briefing(
    client: genai.Client,
    tab_name: str,
    entries: List[Dict],
    curated_count: int = 10,
) -> Optional[TabBriefing]:
    if not entries:
        return None

    feed_lines = []
    for idx, item in enumerate(entries, start=1):
        feed_lines.append(
            f"{idx}. [{item['source']}] {item['title']}\n"
            f"   URL: {item['url']}\n"
            f"   Snippet: {item['summary'] or 'No snippet.'}"
        )

    prompt = (
        f"You are an expert editor curating the '{tab_name}' section of a daily briefing.\n"
        f"Select up to {curated_count} of the most interesting, diverse, and non-duplicate items "
        f"from the feed entries below. Represent multiple sources where possible.\n"
        f"Rules:\n"
        f"- Preserve each item's exact URL from the input.\n"
        f"- Assign priority P1 (must-read/major), P2 (notable), P3 (interesting), or P4 (light/fun/quote).\n"
        f"- Assign a short 1-2 word category tag suitable for filtering inside '{tab_name}'.\n"
        f"- Write a crisp 2-3 sentence synopsis and 2-3 concise bullet notes.\n"
        f"- For Philosophy quotes or webcomics, include the quote or premise cleanly in the synopsis/notes.\n\n"
        f"FEED ENTRIES:\n" + "\n".join(feed_lines)
    )

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TabBriefing,
                temperature=0.3,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            result = response.parsed
        else:
            result = TabBriefing.model_validate_json(response.text)

        for item in result.items:
            item.priority = normalize_priority(item.priority)
            item.category = (item.category or tab_name).strip()[:28]
        return result
    except Exception as exc:
        print(f"[error] Gemini API failed for tab '{tab_name}': {exc}")
        return None


def build_fallback_tab(tab_name: str, entries: List[Dict], count: int = 8) -> TabBriefing:
    items = []
    for entry in entries[:count]:
        items.append(
            BriefingItem(
                title=entry["title"],
                source=entry["source"],
                url=entry["url"],
                priority="P3",
                category=entry["source"][:20],
                synopsis=entry["summary"] or "Direct feed item (AI synopsis unavailable for this run).",
                notes=[f"Source: {entry['source']}"],
            )
        )
    return TabBriefing(
        tab_summary=f"Latest raw feed updates for {tab_name}.",
        items=items,
    )


def extract_article_blocks(url: str) -> List[tuple]:
    try:
        raw_bytes = fetch_url(url, timeout=ARTICLE_TIMEOUT)
        decoded = raw_bytes.decode("utf-8", errors="replace")
        parser = ReadableTextParser()
        parser.feed(decoded)
        text_len = sum(len(text) for _, text in parser.blocks)
        if text_len < 280:
            return []
        return parser.blocks[:45]
    except Exception as exc:
        print(f"[skip-reader] Could not scrape {url}: {exc}")
        return []


def build_manifest_data_uri() -> str:
    icon_svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 192 192'>"
        "<rect width='192' height='192' rx='28' fill='#040804'/>"
        "<rect x='14' y='14' width='164' height='164' rx='18' fill='none' stroke='#00ff66' stroke-width='8'/>"
        "<text x='96' y='118' text-anchor='middle' font-family='monospace' font-size='84' font-weight='bold' fill='#00ff66'>B</text>"
        "</svg>"
    )
    icon_b64 = base64.b64encode(icon_svg.encode("utf-8")).decode("ascii")
    manifest = {
        "name": "Daily Briefing",
        "short_name": "Briefing",
        "start_url": "./index.html",
        "display": "standalone",
        "background_color": "#040804",
        "theme_color": "#040804",
        "icons": [
            {
                "src": f"data:image/svg+xml;base64,{icon_b64}",
                "sizes": "192x192",
                "type": "image/svg+xml",
                "purpose": "any maskable",
            }
        ],
    }
    manifest_b64 = base64.b64encode(json.dumps(manifest).encode("utf-8")).decode("ascii")
    return f"data:application/manifest+json;base64,{manifest_b64}"


SHARED_CSS = r"""
:root {
  --bg: #040804;
  --bg-elev: #081208;
  --surface: rgba(8, 20, 10, 0.94);
  --surface-2: rgba(12, 28, 15, 0.95);
  --text: #d7ffe4;
  --muted: #76b889;
  --accent: #00ff66;
  --accent-soft: rgba(0, 255, 102, 0.14);
  --border: rgba(0, 255, 102, 0.34);
  --shadow: 0 0 18px rgba(0, 255, 102, 0.08);
  --radius: 0px;
  --pill-radius: 0px;
  --font-head: ui-monospace, "Cascadia Code", "Fira Code", Menlo, Consolas, monospace;
  --font-body: ui-monospace, "Cascadia Code", "Fira Code", Menlo, Consolas, monospace;
  --p1: #ff4d6d;
  --p2: #ffbe0b;
  --p3: #00ff66;
  --p4: #64dfdf;
}

/* MATRIX STYLE */
html[data-style="matrix"][data-theme="dark"] {
  --bg: #040804;
  --bg-elev: #071108;
  --surface: rgba(7, 18, 9, 0.94);
  --surface-2: rgba(11, 27, 14, 0.95);
  --text: #d8ffe4;
  --muted: #6cb882;
  --accent: #00ff66;
  --accent-soft: rgba(0, 255, 102, 0.14);
  --border: rgba(0, 255, 102, 0.35);
  --shadow: 0 0 18px rgba(0, 255, 102, 0.1);
  --radius: 0px;
  --pill-radius: 0px;
  --font-head: ui-monospace, "Cascadia Code", Menlo, Consolas, monospace;
  --font-body: ui-monospace, "Cascadia Code", Menlo, Consolas, monospace;
}

html[data-style="matrix"][data-theme="light"] {
  --bg: #edf5ee;
  --bg-elev: #e1efe3;
  --surface: #f6fbf7;
  --surface-2: #e7f3e9;
  --text: #0b2913;
  --muted: #356943;
  --accent: #007a33;
  --accent-soft: rgba(0, 122, 51, 0.12);
  --border: rgba(0, 122, 51, 0.35);
  --shadow: none;
  --radius: 0px;
  --pill-radius: 0px;
  --font-head: ui-monospace, "Cascadia Code", Menlo, Consolas, monospace;
  --font-body: ui-monospace, "Cascadia Code", Menlo, Consolas, monospace;
  --p1: #c1121f;
  --p2: #9c6600;
  --p3: #007a33;
  --p4: #005f73;
}

/* BROADSHEET STYLE */
html[data-style="broadsheet"][data-theme="light"] {
  --bg: #f6f2e9;
  --bg-elev: #efe9dc;
  --surface: #fbf9f4;
  --surface-2: #f1ece0;
  --text: #1b1917;
  --muted: #625b52;
  --accent: #8b1e1e;
  --accent-soft: rgba(139, 30, 30, 0.1);
  --border: rgba(27, 25, 23, 0.22);
  --shadow: none;
  --radius: 2px;
  --pill-radius: 2px;
  --font-head: Georgia, "Times New Roman", Times, serif;
  --font-body: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --p1: #9b1c1c;
  --p2: #92400e;
  --p3: #1e40af;
  --p4: #4b5563;
}

html[data-style="broadsheet"][data-theme="dark"] {
  --bg: #161513;
  --bg-elev: #1e1c19;
  --surface: #201e1b;
  --surface-2: #282521;
  --text: #ece6da;
  --muted: #a69c8e;
  --accent: #e07a5f;
  --accent-soft: rgba(224, 122, 95, 0.14);
  --border: rgba(236, 230, 218, 0.18);
  --shadow: none;
  --radius: 2px;
  --pill-radius: 2px;
  --font-head: Georgia, "Times New Roman", Times, serif;
  --font-body: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --p1: #f87171;
  --p2: #fbbf24;
  --p3: #93c5fd;
  --p4: #9ca3af;
}

/* GLASS STYLE */
html[data-style="glass"][data-theme="dark"] {
  --bg: #0b1020;
  --bg-elev: rgba(18, 26, 48, 0.72);
  --surface: rgba(255, 255, 255, 0.07);
  --surface-2: rgba(255, 255, 255, 0.12);
  --text: #f1f5f9;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --accent-soft: rgba(56, 189, 248, 0.18);
  --border: rgba(255, 255, 255, 0.16);
  --shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
  --radius: 18px;
  --pill-radius: 999px;
  --font-head: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-body: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --p1: #fb7185;
  --p2: #fbbf24;
  --p3: #38bdf8;
  --p4: #a78bfa;
}

html[data-style="glass"][data-theme="light"] {
  --bg: #e8f0fe;
  --bg-elev: rgba(255, 255, 255, 0.68);
  --surface: rgba(255, 255, 255, 0.65);
  --surface-2: rgba(255, 255, 255, 0.85);
  --text: #0f172a;
  --muted: #475569;
  --accent: #2563eb;
  --accent-soft: rgba(37, 99, 235, 0.14);
  --border: rgba(15, 23, 42, 0.12);
  --shadow: 0 10px 28px rgba(37, 99, 235, 0.1);
  --radius: 18px;
  --pill-radius: 999px;
  --font-head: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-body: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --p1: #e11d48;
  --p2: #d97706;
  --p3: #2563eb;
  --p4: #7c3aed;
}

* {
  box-sizing: border-box;
  -webkit-tap-highlight-color: transparent;
}

html, body {
  margin: 0;
  padding: 0;
  min-height: 100%;
  background-color: var(--bg);
  color: var(--text);
  font-family: var(--font-body);
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}

html[data-style="matrix"] body {
  background-image:
    linear-gradient(rgba(0, 255, 102, 0.045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0, 255, 102, 0.045) 1px, transparent 1px);
  background-size: 24px 24px;
}

html[data-style="matrix"][data-theme="dark"] body::after {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 999;
  background: repeating-linear-gradient(
    to bottom,
    rgba(0, 0, 0, 0) 0px,
    rgba(0, 0, 0, 0) 2px,
    rgba(0, 0, 0, 0.16) 3px
  );
}

html[data-style="glass"][data-theme="dark"] body {
  background-image:
    radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.22), transparent 42%),
    radial-gradient(circle at 88% 18%, rgba(167, 139, 250, 0.2), transparent 45%),
    radial-gradient(circle at 50% 92%, rgba(16, 185, 129, 0.14), transparent 45%);
  background-attachment: fixed;
}

html[data-style="glass"][data-theme="light"] body {
  background-image:
    radial-gradient(circle at 15% 12%, rgba(59, 130, 246, 0.2), transparent 44%),
    radial-gradient(circle at 85% 16%, rgba(236, 72, 153, 0.14), transparent 42%),
    radial-gradient(circle at 50% 90%, rgba(14, 165, 233, 0.16), transparent 45%);
  background-attachment: fixed;
}

a {
  color: var(--accent);
  text-decoration: none;
}

.wrap {
  max-width: 1120px;
  margin: 0 auto;
  padding: env(safe-area-inset-top, 0px) 14px calc(36px + env(safe-area-inset-bottom, 0px));
}

.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 14px 0 10px;
  border-bottom: 1px solid var(--border);
}

html[data-style="broadsheet"] .topbar {
  border-bottom: 3px double var(--border);
}

.brand h1 {
  margin: 0;
  font-family: var(--font-head);
  font-size: 1.35rem;
  letter-spacing: 0.03em;
}

html[data-style="matrix"] .brand h1::before {
  content: "> ";
  color: var(--accent);
}

html[data-style="broadsheet"] .brand h1 {
  font-size: 1.65rem;
  letter-spacing: -0.01em;
}

.brand .meta {
  font-size: 0.78rem;
  color: var(--muted);
  margin-top: 2px;
}

.controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.btn {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  font-family: var(--font-body);
  font-size: 0.78rem;
  padding: 6px 10px;
  border-radius: var(--pill-radius);
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.btn:hover {
  border-color: var(--accent);
}

.btn.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent);
  font-weight: 600;
}

.seg {
  display: inline-flex;
  border: 1px solid var(--border);
  border-radius: var(--pill-radius);
  overflow: hidden;
  background: var(--surface);
}

.seg .btn {
  border: 0;
  border-right: 1px solid var(--border);
  border-radius: 0;
  padding: 6px 9px;
}

.seg .btn:last-child {
  border-right: 0;
}

.tabs {
  display: flex;
  gap: 6px;
  overflow-x: auto;
  padding: 12px 0 8px;
  scrollbar-width: none;
}

.tabs::-webkit-scrollbar {
  display: none;
}

.tab-btn {
  flex: 0 0 auto;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  font-family: var(--font-head);
  font-size: 0.85rem;
  padding: 7px 13px;
  border-radius: var(--pill-radius);
  cursor: pointer;
  white-space: nowrap;
}

.tab-btn.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent);
  font-weight: 700;
}

.tab-count {
  opacity: 0.75;
  font-size: 0.74rem;
  margin-left: 5px;
}

.sticky-bar {
  position: sticky;
  top: 0;
  z-index: 50;
  background: var(--bg-elev);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 10px;
  margin: 6px 0 14px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.search-row {
  display: flex;
  gap: 8px;
  align-items: center;
}

.search-input {
  width: 100%;
  padding: 9px 12px;
  border: 1px solid var(--border);
  border-radius: var(--pill-radius);
  background: var(--surface);
  color: var(--text);
  font-family: var(--font-body);
  font-size: 0.9rem;
  outline: none;
}

.search-input:focus {
  border-color: var(--accent);
}

.pill-row {
  display: flex;
  gap: 6px;
  overflow-x: auto;
  scrollbar-width: none;
  padding-bottom: 2px;
}

.pill-row::-webkit-scrollbar {
  display: none;
}

.pill {
  flex: 0 0 auto;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  font-family: var(--font-body);
  font-size: 0.75rem;
  padding: 4px 10px;
  border-radius: var(--pill-radius);
  cursor: pointer;
}

.pill.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent);
  font-weight: 600;
}

.tab-summary {
  margin: 0 0 14px;
  padding: 10px 12px;
  border-left: 3px solid var(--accent);
  background: var(--surface);
  border-radius: var(--radius);
  font-size: 0.9rem;
  color: var(--muted);
}

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
  gap: 14px;
}

html[data-style="broadsheet"] .grid {
  gap: 18px;
}

.card {
  display: flex;
  flex-direction: column;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
  padding: 14px;
}

html[data-style="glass"] .card {
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
}

html[data-style="broadsheet"] .card {
  border-top: 2px solid var(--border);
}

.card-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  font-size: 0.74rem;
  color: var(--muted);
  margin-bottom: 8px;
}

.badge {
  font-family: var(--font-head);
  font-weight: 700;
  padding: 2px 7px;
  border-radius: var(--pill-radius);
  border: 1px solid currentColor;
  font-size: 0.7rem;
}

.badge-P1 { color: var(--p1); }
.badge-P2 { color: var(--p2); }
.badge-P3 { color: var(--p3); }
.badge-P4 { color: var(--p4); }

.cat-tag {
  padding: 2px 7px;
  border-radius: var(--pill-radius);
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--text);
}

.card h2 {
  margin: 0 0 8px;
  font-family: var(--font-head);
  font-size: 1.05rem;
  line-height: 1.32;
}

html[data-style="broadsheet"] .card h2 {
  font-size: 1.18rem;
}

.synopsis {
  margin: 0 0 10px;
  font-size: 0.88rem;
  color: var(--text);
  opacity: 0.92;
}

.notes {
  margin: 0 0 14px;
  padding-left: 18px;
  font-size: 0.82rem;
  color: var(--muted);
}

.notes li {
  margin-bottom: 4px;
}

.card-actions {
  margin-top: auto;
  padding-top: 10px;
  border-top: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.btn-primary {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 7px 12px;
  border-radius: var(--pill-radius);
  border: 1px solid var(--accent);
  background: var(--accent-soft);
  color: var(--accent);
  font-family: var(--font-head);
  font-size: 0.8rem;
  font-weight: 600;
}

.btn-ext {
  font-size: 0.78rem;
  color: var(--muted);
  padding: 6px 8px;
}

.btn-ext:hover {
  color: var(--accent);
}

.empty-state {
  text-align: center;
  padding: 36px 16px;
  border: 1px dashed var(--border);
  border-radius: var(--radius);
  color: var(--muted);
}

/* READER PAGE */
.reader-shell {
  max-width: 760px;
  margin: 0 auto;
  padding: env(safe-area-inset-top, 0px) 16px calc(48px + env(safe-area-inset-bottom, 0px));
}

.reader-card {
  margin-top: 16px;
  padding: 20px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  box-shadow: var(--shadow);
}

html[data-style="glass"] .reader-card {
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
}

.reader-card h1 {
  font-family: var(--font-head);
  font-size: 1.5rem;
  line-height: 1.28;
  margin: 10px 0 12px;
}

.reader-ai-box {
  padding: 12px 14px;
  margin: 14px 0 18px;
  background: var(--surface-2);
  border-left: 3px solid var(--accent);
  border-radius: var(--radius);
  font-size: 0.9rem;
}

.reader-body p {
  margin: 0 0 14px;
  font-size: 0.97rem;
  line-height: 1.68;
}

.reader-body h2, .reader-body h3, .reader-body h4 {
  font-family: var(--font-head);
  margin: 22px 0 10px;
}

.reader-body blockquote {
  margin: 16px 0;
  padding: 10px 14px;
  border-left: 3px solid var(--accent);
  background: var(--surface-2);
  color: var(--muted);
}

.fallback-note {
  font-size: 0.84rem;
  color: var(--muted);
  padding: 10px 12px;
  border: 1px dashed var(--border);
  border-radius: var(--radius);
  margin-bottom: 14px;
}
"""

SHARED_THEME_JS = r"""
(function () {
  var THEME_KEY = "briefing_theme";
  var STYLE_KEY = "briefing_style";
  var THEME_COLORS = {
    "matrix:dark": "#040804",
    "matrix:light": "#edf5ee",
    "broadsheet:dark": "#161513",
    "broadsheet:light": "#f6f2e9",
    "glass:dark": "#0b1020",
    "glass:light": "#e8f0fe"
  };

  function getSavedStyle() {
    var s = localStorage.getItem(STYLE_KEY);
    return (s === "matrix" || s === "broadsheet" || s === "glass") ? s : "matrix";
  }

  function getSavedTheme() {
    var t = localStorage.getItem(THEME_KEY);
    return (t === "dark" || t === "light") ? t : "dark";
  }

  function applyPrefs(style, theme) {
    document.documentElement.setAttribute("data-style", style);
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(STYLE_KEY, style);
    localStorage.setItem(THEME_KEY, theme);

    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute("content", THEME_COLORS[style + ":" + theme] || "#040804");
    }

    document.querySelectorAll("[data-set-style]").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-set-style") === style);
    });
    var themeBtn = document.getElementById("themeToggle");
    if (themeBtn) {
      themeBtn.textContent = theme === "dark" ? "Light" : "Dark";
    }
  }

  window.BriefingPrefs = {
    init: function () {
      applyPrefs(getSavedStyle(), getSavedTheme());
      document.querySelectorAll("[data-set-style]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          applyPrefs(btn.getAttribute("data-set-style"), getSavedTheme());
        });
      });
      var themeBtn = document.getElementById("themeToggle");
      if (themeBtn) {
        themeBtn.addEventListener("click", function () {
          var next = getSavedTheme() === "dark" ? "light" : "dark";
          applyPrefs(getSavedStyle(), next);
        });
      }
    }
  };

  applyPrefs(getSavedStyle(), getSavedTheme());
})();
"""


def render_reader_page(
    item: BriefingItem,
    tab_name: str,
    blocks: List[tuple],
    generated_at: str,
    manifest_uri: str,
) -> str:
    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in item.notes)
    if blocks:
        body_parts = []
        for tag, text in blocks:
            safe = html.escape(text)
            if tag in {"h1", "h2"}:
                body_parts.append(f"<h2>{safe}</h2>")
            elif tag in {"h3", "h4"}:
                body_parts.append(f"<h3>{safe}</h3>")
            elif tag == "blockquote":
                body_parts.append(f"<blockquote>{safe}</blockquote>")
            elif tag == "li":
                body_parts.append(f"<p>&bull; {safe}</p>")
            else:
                body_parts.append(f"<p>{safe}</p>")
        article_body = "\n".join(body_parts)
    else:
        article_body = (
            '<div class="fallback-note">'
            "Full article text could not be extracted from the publisher (blocked, paywalled, or timed out). "
            "Showing AI synopsis and key notes above, or open the original link below."
            "</div>"
        )

    template = """<!DOCTYPE html>
<html lang="en" data-style="matrix" data-theme="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
  <meta name="mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="theme-color" content="#040804">
  <link rel="manifest" href="__MANIFEST__">
  <title>__TITLE__ — Reader</title>
  <style>__CSS__</style>
</head>
<body>
  <div class="reader-shell">
    <header class="topbar">
      <a class="btn" href="../index.html">&larr; Briefing</a>
      <div class="controls">
        <div class="seg" role="group" aria-label="UI Style">
          <button class="btn" data-set-style="matrix">Matrix</button>
          <button class="btn" data-set-style="broadsheet">Broadsheet</button>
          <button class="btn" data-set-style="glass">Glass</button>
        </div>
        <button class="btn" id="themeToggle">Light</button>
      </div>
    </header>

    <article class="reader-card">
      <div class="card-meta">
        <span class="badge badge-__PRIORITY__">__PRIORITY__</span>
        <span class="cat-tag">__TAB__</span>
        <span class="cat-tag">__CATEGORY__</span>
        <span>__SOURCE__</span>
      </div>
      <h1>__TITLE__</h1>
      <div class="reader-ai-box">
        <strong>AI Synopsis:</strong> __SYNOPSIS__
        <ul class="notes" style="margin-top:8px; margin-bottom:0;">__NOTES__</ul>
      </div>
      <div class="reader-body">
        __BODY__
      </div>
      <div class="card-actions" style="margin-top:20px;">
        <a class="btn-primary" href="__URL__" target="_blank" rel="noopener noreferrer">Open Original &nearr;</a>
        <span class="btn-ext">Updated __UPDATED__</span>
      </div>
    </article>
  </div>
  <script>__THEME_JS__</script>
  <script>window.BriefingPrefs.init();</script>
</body>
</html>
"""
    return (
        template.replace("__MANIFEST__", manifest_uri)
        .replace("__CSS__", SHARED_CSS)
        .replace("__THEME_JS__", SHARED_THEME_JS)
        .replace("__TITLE__", html.escape(item.title))
        .replace("__PRIORITY__", html.escape(item.priority))
        .replace("__TAB__", html.escape(tab_name))
        .replace("__CATEGORY__", html.escape(item.category))
        .replace("__SOURCE__", html.escape(item.source))
        .replace("__SYNOPSIS__", html.escape(item.synopsis))
        .replace("__NOTES__", notes_html)
        .replace("__BODY__", article_body)
        .replace("__URL__", html.escape(item.url, quote=True))
        .replace("__UPDATED__", html.escape(generated_at))
    )


def render_main_page(payload: Dict, generated_at: str, manifest_uri: str) -> str:
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    app_js = r"""
(function () {
  window.BriefingPrefs.init();

  var DATA = window.BRIEFING_DATA;
  var TAB_NAMES = Object.keys(DATA.tabs);
  var activeTab = localStorage.getItem("briefing_active_tab");
  if (!activeTab || !DATA.tabs[activeTab]) {
    activeTab = TAB_NAMES[0] || "";
  }
  var activePriority = "ALL";
  var activeCategory = "ALL";
  var searchQuery = "";

  var tabsEl = document.getElementById("tabsBar");
  var summaryEl = document.getElementById("tabSummary");
  var gridEl = document.getElementById("cardsGrid");
  var priorityEl = document.getElementById("priorityPills");
  var categoryEl = document.getElementById("categoryPills");
  var searchEl = document.getElementById("searchInput");

  function esc(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderTabs() {
    tabsEl.innerHTML = TAB_NAMES.map(function (name) {
      var count = (DATA.tabs[name].items || []).length;
      var cls = name === activeTab ? "tab-btn active" : "tab-btn";
      return '<button class="' + cls + '" data-tab="' + esc(name) + '">' +
        esc(name) + '<span class="tab-count">' + count + '</span></button>';
    }).join("");

    tabsEl.querySelectorAll("[data-tab]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        activeTab = btn.getAttribute("data-tab");
        localStorage.setItem("briefing_active_tab", activeTab);
        activeCategory = "ALL";
        renderTabs();
        renderCategories();
        renderCards();
      });
    });
  }

  function renderPriorities() {
    var tiers = ["ALL", "P1", "P2", "P3", "P4"];
    priorityEl.innerHTML = tiers.map(function (p) {
      var label = p === "ALL" ? "All Priorities" : p;
      var cls = p === activePriority ? "pill active" : "pill";
      return '<button class="' + cls + '" data-priority="' + p + '">' + label + '</button>';
    }).join("");

    priorityEl.querySelectorAll("[data-priority]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        activePriority = btn.getAttribute("data-priority");
        renderPriorities();
        renderCards();
      });
    });
  }

  function renderCategories() {
    var tabData = DATA.tabs[activeTab] || { items: [] };
    var cats = [];
    (tabData.items || []).forEach(function (item) {
      if (item.category && cats.indexOf(item.category) === -1) {
        cats.push(item.category);
      }
    });
    var allCats = ["ALL"].concat(cats);
    categoryEl.innerHTML = allCats.map(function (c) {
      var label = c === "ALL" ? "All Topics" : c;
      var cls = c === activeCategory ? "pill active" : "pill";
      return '<button class="' + cls + '" data-cat="' + esc(c) + '">' + esc(label) + '</button>';
    }).join("");

    categoryEl.querySelectorAll("[data-cat]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        activeCategory = btn.getAttribute("data-cat");
        renderCategories();
        renderCards();
      });
    });
  }

  function renderCards() {
    var tabData = DATA.tabs[activeTab] || { tab_summary: "", items: [] };
    summaryEl.textContent = tabData.tab_summary || "";

    var q = searchQuery.trim().toLowerCase();
    var filtered = (tabData.items || []).filter(function (item) {
      if (activePriority !== "ALL" && item.priority !== activePriority) {
        return false;
      }
      if (activeCategory !== "ALL" && item.category !== activeCategory) {
        return false;
      }
      if (q) {
        var hay = (
          item.title + " " +
          item.source + " " +
          item.category + " " +
          item.synopsis + " " +
          (item.notes || []).join(" ")
        ).toLowerCase();
        if (hay.indexOf(q) === -1) {
          return false;
        }
      }
      return true;
    });

    if (!filtered.length) {
      gridEl.innerHTML = '<div class="empty-state">No briefing items match your current filter.</div>';
      return;
    }

    gridEl.innerHTML = filtered.map(function (item) {
      var notesHtml = (item.notes || []).map(function (n) {
        return "<li>" + esc(n) + "</li>";
      }).join("");

      return (
        '<article class="card">' +
          '<div class="card-meta">' +
            '<span class="badge badge-' + esc(item.priority) + '">' + esc(item.priority) + '</span>' +
            '<span class="cat-tag">' + esc(item.category) + '</span>' +
            '<span>' + esc(item.source) + '</span>' +
          '</div>' +
          '<h2>' + esc(item.title) + '</h2>' +
          '<p class="synopsis">' + esc(item.synopsis) + '</p>' +
          (notesHtml ? '<ul class="notes">' + notesHtml + '</ul>' : '') +
          '<div class="card-actions">' +
            '<a class="btn-primary" href="' + esc(item.reader_path) + '">In-page view</a>' +
            '<a class="btn-ext" href="' + esc(item.url) + '" target="_blank" rel="noopener noreferrer">Original &nearr;</a>' +
          '</div>' +
        '</article>'
      );
    }).join("");
  }

  searchEl.addEventListener("input", function () {
    searchQuery = searchEl.value;
    renderCards();
  });

  renderTabs();
  renderPriorities();
  renderCategories();
  renderCards();
})();
"""

    template = """<!DOCTYPE html>
<html lang="en" data-style="matrix" data-theme="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
  <meta name="mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="theme-color" content="#040804">
  <link rel="manifest" href="__MANIFEST__">
  <title>Daily Briefing</title>
  <style>__CSS__</style>
</head>
<body>
  <div class="wrap">
    <header class="topbar">
      <div class="brand">
        <h1>DAILY BRIEFING</h1>
        <div class="meta">Updated __UPDATED__</div>
      </div>
      <div class="controls">
        <div class="seg" role="group" aria-label="UI Style">
          <button class="btn" data-set-style="matrix">Matrix</button>
          <button class="btn" data-set-style="broadsheet">Broadsheet</button>
          <button class="btn" data-set-style="glass">Glass</button>
        </div>
        <button class="btn" id="themeToggle">Light</button>
      </div>
    </header>

    <nav class="tabs" id="tabsBar" aria-label="Briefing Tabs"></nav>

    <section class="sticky-bar" aria-label="Filters">
      <div class="search-row">
        <input type="search" id="searchInput" class="search-input" placeholder="Filter headlines, sources, notes..." autocomplete="off">
      </div>
      <div class="pill-row" id="priorityPills"></div>
      <div class="pill-row" id="categoryPills"></div>
    </section>

    <p class="tab-summary" id="tabSummary"></p>
    <main class="grid" id="cardsGrid"></main>
  </div>

  <script>window.BRIEFING_DATA = __DATA_JSON__;</script>
  <script>__THEME_JS__</script>
  <script>__APP_JS__</script>
</body>
</html>
"""
    return (
        template.replace("__MANIFEST__", manifest_uri)
        .replace("__CSS__", SHARED_CSS)
        .replace("__UPDATED__", html.escape(generated_at))
        .replace("__DATA_JSON__", safe_json)
        .replace("__THEME_JS__", SHARED_THEME_JS)
        .replace("__APP_JS__", app_js)
    )


def main() -> int:
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        print("[error] GEMINI_API_KEY is not set.")
        if os.path.exists(OUTPUT_HTML):
            print("[info] Keeping existing daily_briefing.html intact.")
            return 0
        return 1

    client = genai.Client(api_key=api_key)
    generated_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    manifest_uri = build_manifest_data_uri()

    raw_by_tab: Dict[str, List[Dict]] = {}
    curated_by_tab: Dict[str, TabBriefing] = {}
    any_ai_success = False

    for tab_name, tab_cfg in TABS.items():
        entries = fetch_tab_entries(tab_name, tab_cfg)
        raw_by_tab[tab_name] = entries
        if not entries:
            print(f"[skip] No entries fetched for tab '{tab_name}'.")
            continue

        result = generate_briefing(
            client=client,
            tab_name=tab_name,
            entries=entries,
            curated_count=tab_cfg.get("curated_count", 10),
        )
        if result is not None and result.items:
            curated_by_tab[tab_name] = result
            any_ai_success = True
            print(f"[ai] {tab_name}: curated {len(result.items)} items")
        else:
            curated_by_tab[tab_name] = build_fallback_tab(tab_name, entries)
            print(f"[fallback] {tab_name}: using raw feed items")

        time.sleep(1.5)

    if not any_ai_success and os.path.exists(OUTPUT_HTML):
        print("[warn] Gemini API failed across all tabs; keeping existing daily_briefing.html intact.")
        return 0

    if os.path.exists(ARTICLES_DIR):
        shutil.rmtree(ARTICLES_DIR)
    os.makedirs(ARTICLES_DIR, exist_ok=True)

    payload: Dict[str, Dict] = {"generated_at": generated_at, "tabs": {}}
    item_counter = 0

    for tab_name in TABS.keys():
        tab_briefing = curated_by_tab.get(tab_name)
        if not tab_briefing:
            payload["tabs"][tab_name] = {
                "tab_summary": f"No items available for {tab_name} today.",
                "items": [],
            }
            continue

        tab_items_out = []
        for item in tab_briefing.items:
            item_counter += 1
            filename = f"item-{item_counter:02d}.html"
            reader_rel_path = f"{ARTICLES_DIR}/{filename}"
            blocks = extract_article_blocks(item.url)
            reader_html = render_reader_page(
                item=item,
                tab_name=tab_name,
                blocks=blocks,
                generated_at=generated_at,
                manifest_uri=manifest_uri,
            )
            with open(reader_rel_path, "w", encoding="utf-8") as fh:
                fh.write(reader_html)

            tab_items_out.append(
                {
                    "title": item.title,
                    "source": item.source,
                    "url": item.url,
                    "priority": item.priority,
                    "category": item.category,
                    "synopsis": item.synopsis,
                    "notes": item.notes,
                    "reader_path": reader_rel_path,
                }
            )

        payload["tabs"][tab_name] = {
            "tab_summary": tab_briefing.tab_summary,
            "items": tab_items_out,
        }

    main_html = render_main_page(payload, generated_at, manifest_uri)
    with open(OUTPUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(main_html)

    print(f"[done] Wrote {OUTPUT_HTML} and {item_counter} reader pages in {ARTICLES_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
