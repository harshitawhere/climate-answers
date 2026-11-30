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


MAX_HEADING_WORDS = 25  # longer "big text" is a pull quote or call-out, not a heading
STOP_HEADINGS = {"references"}  # everything from here on is bibliography and index
REPEAT_SHARE = 0.10  # a line on this share of pages (or 3+) is a running header or footer


def _headings(page, body_size: float) -> list[str]:
    """Big-text blocks on the page, top to bottom; bare numbers and figure labels are dropped."""
    big = page.filter(lambda o: o.get("object_type") != "char" or o.get("size", 0) >= body_size * HEADING_RATIO)
    words = big.extract_words(extra_attrs=["size"])
    if not words:
        return []
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if lines and abs(lines[-1][0]["top"] - w["top"]) < 2:
            lines[-1].append(w)
        else:
            lines.append([w])
    blocks: list[list[list[dict]]] = []
    for line in lines:
        prev = blocks[-1][-1] if blocks else None
        if prev and line[0]["top"] - prev[0]["top"] <= 1.6 * prev[0]["size"]:
            blocks[-1].append(line)
        else:
            blocks.append([line])
    out = []
    for block in blocks:
        text = re.sub(r"\s+", " ", " ".join(w["text"] for line in block for w in line)).strip()
        if re.search(r"[A-Za-z]{3,}", text) and len(text.split()) <= MAX_HEADING_WORDS:
            out.append(text)
    return out


def _gutter(page) -> float | None:
    """x of the gap between two text columns, or None for a single-column page."""
    words = page.extract_words()
    if len(words) < 6:
        return None
    n_lines = len({round(w["top"]) for w in words})
    best = None
    for x in range(int(page.width * 0.35), int(page.width * 0.65)):
        crossing = sum(1 for w in words if w["x0"] < x < w["x1"])
        left = sum(1 for w in words if w["x1"] <= x)
        if left < 0.2 * len(words) or len(words) - left - crossing < 0.2 * len(words):
            continue
        if best is None or crossing < best[0]:
            best = (crossing, [x])
        elif crossing == best[0]:
            best[1].append(x)
    if best is None or best[0] > 0.1 * n_lines:
        return None
    xs = best[1]
    return (xs[0] + xs[-1]) / 2


def _side(gutter: float, left: bool):
    def keep(obj):
        if obj.get("x0") is None:
            return True
        return ((obj["x0"] + obj["x1"]) / 2 < gutter) == left
    return keep


def _outside(bboxes):
    def keep(obj):
        x0, top, x1, bottom = obj.get("x0"), obj.get("top"), obj.get("x1"), obj.get("bottom")
        if x0 is None:
            return True
        cx, cy = (x0 + x1) / 2, (top + bottom) / 2
        return not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in bboxes)
    return keep


def _page_lines(page) -> list[str]:
    tables = page.find_tables()
    outside = _outside([t.bbox for t in tables])
    gutter = _gutter(page.filter(outside))
    parts = [outside] if gutter is None else [lambda o, f=_side(gutter, True): outside(o) and f(o),
                                              lambda o, f=_side(gutter, False): outside(o) and f(o)]
    lines = []
    for keep in parts:
        text = page.filter(keep).extract_text() or ""
        lines += [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines += [line for t in tables for line in table_to_lines(t.extract())]
    return [line for line in lines if line]


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line)


def extract_pdf(entry: SourceEntry, path: Path) -> list[Section]:
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        body = _body_size(pdf)
        for number, page in enumerate(pdf.pages, start=1):
            pages.append((number, _headings(page, body), _page_lines(page)))
    seen = Counter(shape for _, _, lines in pages for shape in {_shape(l) for l in lines if len(l.split()) <= 12})
    repeated = {shape for shape, n in seen.items() if n >= max(3, REPEAT_SHARE * len(pages))}

    sections: list[Section] = []
    heading = entry.title
    for number, headings, lines in pages:
        if any(h.lower() in STOP_HEADINGS for h in headings):
            break
        page_heading = " · ".join(headings) if headings else heading
        heading = headings[-1] if headings else heading
        text = "\n".join(l for l in lines if _shape(l) not in repeated)
        if text:
            sections.append(Section(entry.id, entry.title, entry.url, page_heading, None, number, latest_year(text), text, "pdf"))
    return sections
