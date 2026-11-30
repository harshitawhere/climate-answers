import json
import re
from collections import Counter
from pathlib import Path

import pytest

from evals.schema import load_eval_items

RAW = Path(__file__).resolve().parents[2] / "corpus" / "raw"


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def test_counts():
    items = load_eval_items()
    assert 48 <= len(items) <= 52
    splits = Counter(i.split for i in items)
    assert splits["dev"] == 20 and splits["test"] == 30
    kinds = Counter(i.kind for i in items)
    assert kinds["answerable"] >= 25 and kinds["not_covered"] >= 8 and kinds["conflict"] >= 4 and kinds["adversarial"] >= 3
    assert sum(i.uses_pdf_table for i in items) >= 6
    for split in ("dev", "test"):
        assert {i.kind for i in items if i.split == split} == {"answerable", "not_covered", "conflict", "adversarial"}


def test_ids_unique():
    ids = [i.id for i in load_eval_items()]
    assert len(ids) == len(set(ids))


def test_answerable_have_gold():
    for i in load_eval_items():
        if i.kind in ("answerable", "conflict"):
            assert i.gold_answer and i.gold_quotes, i.id
        if i.kind == "conflict":
            assert len(i.gold_quotes) >= 2, i.id


def _source_texts() -> dict[str, str]:
    from ingest.extract_html import extract_article
    from ingest.extract_pdf import extract_pdf
    from ingest.fetch import load_manifest
    from ingest.owid_charts import chart_sections

    texts = {}
    for e in load_manifest():
        main = RAW / f"{e.id}.{ {'article': 'html', 'pdf': 'pdf', 'chart': 'csv'}[e.kind] }"
        if not main.exists():
            continue
        if e.kind == "article":
            secs = extract_article(e, main.read_text())
        elif e.kind == "pdf":
            secs = extract_pdf(e, main)
        else:
            secs = chart_sections(e, main.read_text(), json.loads((RAW / f"{e.id}.metadata.json").read_text()))
        texts[e.id] = norm(" ".join(s.text for s in secs))
    return texts


@pytest.mark.skipif(not RAW.exists(), reason="corpus not downloaded")
def test_gold_quotes_exist_in_extracted_text():
    texts = _source_texts()
    missing = []
    for i in load_eval_items():
        for q in i.gold_quotes:
            if q.source_id not in texts:
                missing.append(f"{i.id}: source {q.source_id} not available")
            elif norm(q.quote) not in texts[q.source_id]:
                missing.append(f"{i.id}: quote not found in {q.source_id}: {q.quote[:60]}")
    assert not missing, "\n".join(missing)
