"""Turn a report PDF into one Section per page, with tables flattened into searchable lines."""

import re
from collections import Counter
from pathlib import Path

import pdfplumber

from ingest.extract_html import latest_year
from ingest.types import Section, SourceEntry

HEADING_RATIO = 1.35  # a line this much bigger than body text counts as a heading


def table_to_lines(table: list[list[str | None]]) -> list[str]:
    """One line per data row, each cell prefixed with its column header."""
    if not table:
        return []
    headers = [re.sub(r"\s+", " ", h or "").strip() for h in table[0]]
    lines = []
    for row in table[1:]:
        cells = []
        for header, cell in zip(headers, row):
            value = re.sub(r"\s+", " ", cell or "").strip()
            if value:
                cells.append(f"{header}: {value}" if header else value)
        if cells:
            lines.append(" | ".join(cells))
    return lines


def _body_size(pdf) -> float:
    sizes = Counter(round(c["size"], 1) for page in pdf.pages for c in page.chars)
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _heading(page, body_size: float) -> str | None:
    big = [c for c in page.chars if c["size"] >= body_size * HEADING_RATIO and c["text"].strip()]
    if not big:
        return None
    top_size = max(round(c["size"], 1) for c in big)
    words = page.filter(lambda o: o.get("object_type") != "char" or round(o.get("size", 0), 1) == top_size).extract_words()
    words = [w for w in words if any(abs(w["top"] - c["top"]) < 2 and round(c["size"], 1) == top_size for c in big)]
    text = " ".join(w["text"] for w in words)
    return re.sub(r"\s+", " ", text).strip() or None


def _outside(bboxes):
    def keep(obj):
        x0, top, x1, bottom = obj.get("x0"), obj.get("top"), obj.get("x1"), obj.get("bottom")
        if x0 is None:
            return True
        cx, cy = (x0 + x1) / 2, (top + bottom) / 2
        return not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in bboxes)
    return keep


def extract_pdf(entry: SourceEntry, path: Path) -> list[Section]:
    sections: list[Section] = []
    heading = entry.title
    with pdfplumber.open(str(path)) as pdf:
        body = _body_size(pdf)
        for number, page in enumerate(pdf.pages, start=1):
            heading = _heading(page, body) or heading
            tables = page.find_tables()
            table_lines = [line for t in tables for line in table_to_lines(t.extract())]
            flowing = page.filter(_outside([t.bbox for t in tables])).extract_text() or ""
            flowing = re.sub(r"[ \t]+", " ", flowing).strip()
            text = "\n".join(p for p in (flowing, *table_lines) if p)
            if text:
                sections.append(Section(entry.id, entry.title, entry.url, heading, None, number, latest_year(text), text, "pdf"))
    return sections
