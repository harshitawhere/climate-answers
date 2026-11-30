"""Eval items: hand-written questions with gold answers and the passages that support them."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

QUESTIONS = Path(__file__).resolve().parent / "questions.yaml"


@dataclass
class GoldQuote:
    source_id: str
    quote: str


@dataclass
class EvalItem:
    id: str
    split: Literal["dev", "test"]
    kind: Literal["answerable", "not_covered", "conflict", "adversarial"]
    question: str
    gold_answer: str | None = None
    key_numbers: list[str] = field(default_factory=list)
    gold_quotes: list[GoldQuote] = field(default_factory=list)
    uses_pdf_table: bool = False


def load_eval_items(path: Path = QUESTIONS) -> list[EvalItem]:
    raw = yaml.safe_load(Path(path).read_text())["items"]
    items = []
    for r in raw:
        quotes = [GoldQuote(**q) for q in r.pop("gold_quotes", []) or []]
        items.append(EvalItem(gold_quotes=quotes, **r))
    return items
