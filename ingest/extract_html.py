"""Turn an Our World in Data article page into heading-based Sections."""

import datetime as dt
import re

from bs4 import BeautifulSoup, Tag

from ingest.types import Section, SourceEntry

SKIP_INSIDE = ("figure", "nav", "footer", "aside", "header")
SKIP_CLASSES = ("prominent-link", "centered-article-header", "article-block__key-insights", "related-charts", "all-charts-block")
STOP_HEADINGS = {"endnotes", "cite this work", "past versions", "reuse this work freely", "citation", "footnotes",
                 "acknowledgments", "acknowledgements", "references", "continue reading on our world in data"}
TEXT_TAGS = ("p", "li", "blockquote", "td", "th")
YEAR_RE = re.compile(r"\b(19[89]\d|20\d\d)\b")


def latest_year(text: str) -> int | None:
    this_year = dt.date.today().year
    years = [int(y) for y in YEAR_RE.findall(text) if 1990 <= int(y) <= this_year]
    return max(years) if years else None


def _skipped(el: Tag) -> bool:
    for parent in [el, *el.parents]:
        if not isinstance(parent, Tag):
            continue
        if parent.name in SKIP_INSIDE:
            return True
        classes = " ".join(parent.get("class") or [])
        if any(c in classes for c in SKIP_CLASSES):
            return True
    return False


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_article(entry: SourceEntry, html: str) -> list[Section]:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one("article") or soup.body or soup
    for ref in root.select("a.ref, svg, script, style"):
        ref.decompose()
    sections: list[Section] = []
    h2_text: str | None = None
    heading, anchor = entry.title, None
    parts: list[str] = []

    def flush():
        text = "\n".join(parts).strip()
        if text:
            sections.append(Section(entry.id, entry.title, entry.url, heading, anchor, None, latest_year(text), text, "article"))

    for el in root.find_all(["h2", "h3", *TEXT_TAGS]):
        if el.name in ("h2", "h3"):
            title = _clean(el.get_text(""))
            if title.lower() in STOP_HEADINGS:
                break
            if _skipped(el):
                continue
            flush()
            parts = []
            if el.name == "h2":
                h2_text = title
                heading = title
            else:
                heading = f"{h2_text} › {title}" if h2_text else title
            anchor = el.get("id")
            continue
        if _skipped(el) or el.find_parent(TEXT_TAGS):
            continue
        text = _clean(el.get_text(""))
        if text:
            parts.append(text)
    flush()
    return sections
