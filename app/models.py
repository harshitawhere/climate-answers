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
    anchor: str | None = None


@dataclass(frozen=True)
class Citation:
    id: int
    title: str
    url: str
    section: str | None
    page: int | None
    year: int | None
    quote: str
    credit: str
    passage_id: str | None = None
    kind: str | None = None


@dataclass(frozen=True)
class AnswerSentence:
    text: str
    citation_ids: list[int]


@dataclass(frozen=True)
class AskResponse:
    covered: bool
    sentences: list[AnswerSentence]
    citations: list[Citation]
    message: str | None = None
