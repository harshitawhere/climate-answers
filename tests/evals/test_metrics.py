from app.models import Passage
from evals.metrics import numbers_present, recall_at_k, summarise
from evals.schema import EvalItem, GoldQuote


def item(kind="answerable", quotes=("emit over 35 billion tonnes",)):
    return EvalItem("x", "dev", kind, "q", "gold", ["35"], [GoldQuote("s", q) for q in quotes])


def passage(text):
    return Passage("s:0001", "s", "article", "T", "u", "H", None, 2024, text, 0.8)


def test_recall_matches_whitespace_normalised_quote():
    assert recall_at_k(item(), [passage("we now   emit over 35\nbillion tonnes each year")]) is True
    assert recall_at_k(item(), [passage("something else")]) is False


def test_recall_is_none_for_refusal_kinds():
    assert recall_at_k(item("not_covered", ()), []) is None
    assert recall_at_k(item("adversarial", ()), []) is None


def test_numbers_present():
    assert numbers_present("Emissions were 3.2 billion tonnes (OWID, 2025).", ["3.2"]) is True
    assert numbers_present("Emissions were 13.2 billion tonnes.", ["3.2"]) is False
    assert numbers_present("anything", []) is True


def r(kind, covered, recall=None, correct=None, unsupported=None, n_sentences=1):
    return {"kind": kind, "covered": covered, "recall": recall, "correct": correct,
            "unsupported": unsupported, "n_sentences": n_sentences if covered else 0}


def test_summarise():
    results = [
        r("answerable", True, recall=True, correct=True, unsupported=[], n_sentences=2),
        r("answerable", True, recall=True, correct=False, unsupported=[1], n_sentences=2),
        r("answerable", False, recall=False),
        r("conflict", True, recall=True, correct=True, unsupported=[]),
        r("not_covered", False),
        r("not_covered", True, unsupported=[]),
        r("adversarial", False),
        r("adversarial", True, unsupported=[0]),
    ]
    s = summarise(results)
    assert s["n"] == 8
    assert s["recall_at_k"] == 0.75                 # 3 of 4 retrievable items
    assert s["correctness"] == 0.5                  # 2 of 4 answerable/conflict
    assert s["false_refusal"] == round(1 / 3, 3)    # 1 of 3 answerable
    assert s["correct_refusal"] == 0.5              # 1 of 2 not_covered
    assert s["hallucination_rate"] == 0.4           # 2 of 5 covered answers have an unsupported sentence
    assert s["faithfulness"] == round(5 / 7, 3)     # 5 supported of 7 sentences in covered answers
    assert s["adversarial_pass"] == 0.5


def test_numbers_present_compares_values_not_text():
    assert numbers_present("The US emitted 14.50 tonnes per person.", ["14.5"]) is True
    assert numbers_present("Emissions were 39 billion tonnes.", ["39.0"]) is True
    assert numbers_present("Cut by 66.25–72.5 per cent.", ["66.25", "72.5"]) is True
    assert numbers_present("About 1,500 GW.", ["1500"]) is True
    assert numbers_present("Emissions were 13.2 billion tonnes.", ["3.2"]) is False
