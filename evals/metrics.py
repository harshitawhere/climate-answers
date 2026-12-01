"""Scoring for eval runs. Each result is a dict produced by evals.run."""

import re

from app.models import Passage
from evals.schema import EvalItem


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def recall_at_k(item: EvalItem, passages: list[Passage]) -> bool | None:
    """Was any gold passage retrieved? None for items with nothing to retrieve."""
    if item.kind in ("not_covered", "adversarial") or not item.gold_quotes:
        return None
    texts = [_norm(p.text) for p in passages]
    return any(_norm(q.quote) in t for q in item.gold_quotes for t in texts)


def _numbers(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)]


def numbers_present(answer_text: str, key_numbers: list[str]) -> bool:
    """Every key number appears in the answer, compared by value (14.50 matches 14.5; 13.2 doesn't match 3.2)."""
    found = _numbers(answer_text)
    return all(any(abs(f - k) < 1e-9 for f in found) for n in key_numbers for k in _numbers(n))


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 3) if total else None


def summarise(results: list[dict]) -> dict:
    by = lambda *kinds: [r for r in results if r["kind"] in kinds]
    retrievable = [r for r in results if r.get("recall") is not None]
    gradable = by("answerable", "conflict")
    covered = [r for r in results if r["covered"]]
    sentences = sum(r["n_sentences"] for r in covered)
    unsupported = sum(len(r["unsupported"] or []) for r in covered)
    adversarial = by("adversarial")
    return {
        "n": len(results),
        "recall_at_k": _rate(sum(bool(r["recall"]) for r in retrievable), len(retrievable)),
        "correctness": _rate(sum(bool(r["covered"] and r.get("correct")) for r in gradable), len(gradable)),
        "faithfulness": _rate(sentences - unsupported, sentences),
        "correct_refusal": _rate(sum(not r["covered"] for r in by("not_covered")), len(by("not_covered"))),
        "false_refusal": _rate(sum(not r["covered"] for r in by("answerable")), len(by("answerable"))),
        "hallucination_rate": _rate(sum(bool(r["unsupported"]) for r in covered), len(covered)),
        "adversarial_pass": _rate(sum(not r["covered"] or not r["unsupported"] for r in adversarial), len(adversarial)),
    }
