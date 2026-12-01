"""Split Sections into retrieval-sized Chunks without crossing section boundaries."""

import math
import re
from collections import defaultdict

from ingest.extract_html import latest_year
from ingest.types import Chunk, Section

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def count_tokens(text: str) -> int:
    return math.ceil(len(text.split()) * 1.3)


def _units(section: Section, target_tokens: int) -> list[str]:
    """Lines first; long prose lines become sentences, then word runs. Chart lines are never split."""
    units: list[str] = []
    for line in filter(None, (l.strip() for l in section.text.split("\n"))):
        if section.kind == "chart" or count_tokens(line) <= target_tokens:
            units.append(line)
            continue
        for sentence in SENTENCE_END.split(line):
            if count_tokens(sentence) <= target_tokens:
                units.append(sentence)
            else:
                words = sentence.split()
                step = max(1, int(target_tokens / 1.3))
                units.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
    return units


def _tail(text: str, overlap_tokens: int, kind: str) -> str:
    if overlap_tokens <= 0:
        return ""
    if kind == "chart":
        kept: list[str] = []
        for line in reversed(text.split("\n")):
            if count_tokens("\n".join([line, *kept])) > overlap_tokens:
                break
            kept.insert(0, line)
        return "\n".join(kept)
    words = text.split()
    return " ".join(words[-int(overlap_tokens / 1.3):])


def chunk_sections(sections: list[Section], target_tokens: int = 400, overlap_tokens: int = 50) -> list[Chunk]:
    chunks: list[Chunk] = []
    counters: dict[str, int] = defaultdict(int)

    def emit(section: Section, text: str):
        n = counters[section.source_id]
        counters[section.source_id] += 1
        chunks.append(Chunk(f"{section.source_id}:{n:04d}", section.source_id, section.kind, section.title, section.url,
                            section.heading, section.anchor, section.page,
                            _chunk_year(section, text), text))

    for section in sections:
        current: list[str] = []
        carried = ""
        for unit in _units(section, target_tokens):
            candidate = "\n".join(p for p in (carried, *current, unit) if p)
            if current and count_tokens(candidate) > target_tokens:
                text = "\n".join(p for p in (carried, *current) if p)
                emit(section, text)
                carried = _tail(text, overlap_tokens, section.kind)
                current = []
            current.append(unit)
        if current:
            emit(section, "\n".join(p for p in (carried, *current) if p))
    return chunks


def _chunk_year(section: Section, text: str) -> int | None:
    if section.kind == "pdf":
        return section.year  # the report's year, not the latest year a page mentions
    if section.kind == "chart":
        return latest_year(re.sub(r" · source: [^\n]*", "", text))  # data years only, not the source's "(2026)"
    return latest_year(text)
