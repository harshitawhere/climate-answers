"""Turn Our World in Data chart CSVs into one text Section per entity."""

import csv
import io
from collections import defaultdict

from ingest.types import Section, SourceEntry

SCALES = ((1e12, "trillion"), (1e9, "billion"), (1e6, "million"), (1e3, "thousand"))
UNIT_SYMBOLS = {"degrees Celsius": "°C"}


def humanize(value: float, unit: str) -> str:
    if unit == "%":
        return f"{value:.1f}%"
    if unit == "tonnes":
        for size, word in SCALES:
            if abs(value) >= size:
                return f"{value / size:.1f} {word} tonnes"
        return f"{value:.0f} tonnes"
    symbol = UNIT_SYMBOLS.get(unit, unit)
    return f"{value:.2f} {symbol}".strip()


def chart_sections(entry: SourceEntry, csv_text: str, metadata: dict) -> list[Section]:
    spec = entry.chart
    rows = list(csv.reader(io.StringIO(csv_text)))
    header, data = rows[0], rows[1:]
    value_column = header[3]
    columns = metadata.get("columns", {})
    unit = (columns.get(value_column) or next(iter(columns.values()), {})).get("unit", "")
    citation = metadata.get("chart", {}).get("citation", "Our World in Data")
    base_url = metadata.get("chart", {}).get("originalChartUrl", entry.url)

    by_entity: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    for row in data:
        entity, code, year, value = row[0], row[1], row[2], row[3]
        if entity in spec.entities and value and int(year) >= spec.min_year:
            by_entity[entity].append((int(year), float(value), code))

    sections = []
    for entity in spec.entities:
        points = sorted(by_entity.get(entity, []))
        if not points:
            continue
        lines = [
            f"{entity} · {entry.title} · {year} · {humanize(value, unit)} · source: {citation} via Our World in Data"
            for year, value, _ in points
        ]
        code = points[0][2]
        url = f"{base_url}?country={code}" if code else base_url
        sections.append(Section(entry.id, entry.title, url, f"{entry.title} · {entity}", None, None,
                                points[-1][0], "\n".join(lines), "chart"))
    return sections


def chart_summaries(entry: SourceEntry, csv_text: str, metadata: dict) -> list[Section]:
    """One short section per entity: first year, every fifth year and the latest, so trend questions
    find the start and end values together even when the full series spans several chunks."""
    sections = []
    for full in chart_sections(entry, csv_text, metadata):
        lines = full.text.splitlines()
        parsed = [(int(l.split(" · ")[2]), l.split(" · ")[3]) for l in lines]
        first, last = parsed[0][0], parsed[-1][0]
        keep = [(y, v) for y, v in parsed if y in (first, last) or y % 5 == 0]
        entity = lines[0].split(" · ")[0]
        source = lines[0].split(" · source: ")[1]
        points = " · ".join(f"{y}: {v}" + (" (latest)" if y == last else "") for y, v in keep)
        chart = metadata.get("chart", {})
        parts = [t.strip().rstrip(".") + "." for t in (chart.get("title") if chart.get("title") != entry.title else None,
                                                       chart.get("subtitle")) if t]
        about = f" · about this measure: {' '.join(parts)}" if parts else ""
        text = f"{entity} · {entry.title} · trend {first}–{last} · {points}{about} · source: {source}"
        sections.append(Section(entry.id, entry.title, full.url, f"{full.heading} · summary", None, None, last, text, "chart"))
    return sections
