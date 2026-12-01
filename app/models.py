"""Shapes shared by search, answering and the web layer."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    id: str
    source_id: str
    kind: str
    title: str
    url: str
    heading: str | None
    page: int | None
    year: int | None
    text: str
    similarity: float | None = None
