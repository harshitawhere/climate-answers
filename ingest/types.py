"""Shared shapes for the ingestion pipeline."""

from dataclasses import dataclass, field
from typing import Literal

Kind = Literal["article", "pdf", "chart"]


@dataclass
class ChartSpec:
    slug: str
    entities: list[str]
    min_year: int = 1990


@dataclass
class SourceEntry:
    id: str
    kind: Kind
    title: str
    url: str
    licence: str
    sha256: str | None = None
    fetched_at: str | None = None
    chart: ChartSpec | None = None
    manual: bool = False


@dataclass
class Section:
    source_id: str
    title: str
    url: str
    heading: str
    anchor: str | None
    page: int | None
    year: int | None
    text: str
    kind: Kind


@dataclass
class Chunk:
    id: str
    source_id: str
    kind: Kind
    title: str
    url: str
    heading: str
    anchor: str | None
    page: int | None
    year: int | None
    text: str
    extra: dict = field(default_factory=dict)
