from ingest.chunk import chunk_sections, count_tokens
from ingest.types import Section


def sec(text, heading="H", source="s1", kind="article", page=None, year=None, anchor=None):
    return Section(source, "Title", "https://example.org", heading, anchor, page, year, text, kind)


def para(n, word="word"):
    return " ".join(f"{word}{i}" for i in range(n)) + "."


def test_count_tokens():
    assert count_tokens("a b c d e f g h i j") == 13


def test_never_crosses_section_boundaries():
    chunks = chunk_sections([sec("Alpha text.", heading="A"), sec("Beta text.", heading="B")])
    assert [c.heading for c in chunks] == ["A", "B"]
    assert chunks[0].text == "Alpha text."


def test_splits_long_section_with_overlap():
    text = "\n".join(para(40, f"p{i}w") for i in range(30))  # ~1560 tokens
    chunks = chunk_sections([sec(text)], target_tokens=400, overlap_tokens=50)
    assert len(chunks) >= 4
    for a, b in zip(chunks, chunks[1:]):
        assert count_tokens(a.text) <= 460
        shared = set(a.text.split()) & set(b.text.split())
        assert len(shared) >= 20


def test_carries_page_heading_year_url():
    c = chunk_sections([sec("Body about 2025.", heading="Ch 3", kind="pdf", page=7, year=2025, anchor="x")])[0]
    assert (c.heading, c.page, c.year, c.url, c.kind, c.anchor, c.title) == ("Ch 3", 7, 2025, "https://example.org", "pdf", "x", "Title")


def test_ids_are_stable():
    s = [sec("One.\nTwo."), sec("Three.", source="s2")]
    a, b = chunk_sections(s), chunk_sections(s)
    assert [c.id for c in a] == [c.id for c in b] == ["s1:0000", "s2:0000"]


def test_ids_count_per_source():
    ids = [c.id for c in chunk_sections([sec("A."), sec("B."), sec("C.", source="s2")])]
    assert ids == ["s1:0000", "s1:0001", "s2:0000"]


def test_chart_sections_never_split_mid_line():
    lines = [f"India · Metric · {y} · {y}.5 tonnes · source: X via Our World in Data" for y in range(1990, 2026)]
    chunks = chunk_sections([sec("\n".join(lines), kind="chart")], target_tokens=100, overlap_tokens=0)
    for c in chunks:
        for line in c.text.splitlines():
            assert line in lines


def test_chunk_year_comes_from_its_own_text():
    lines = [f"India · Metric · {y} · {y}.5 tonnes · source: X via Our World in Data" for y in range(1990, 2026)]
    chunks = chunk_sections([sec("\n".join(lines), kind="chart", year=2025)], target_tokens=100, overlap_tokens=0)
    assert chunks[0].year < 2025
    assert chunks[-1].year == 2025


def test_pdf_chunk_keeps_report_year_not_years_in_text():
    [c] = chunk_sections([sec("Targets were first set in 2018 and revised in 2025.", kind="pdf", page=4, year=2026)])
    assert c.year == 2026


def test_chart_chunk_year_comes_from_data_not_source_credit():
    text = ("India · Annual CO₂ emissions · 2004 · 1.1 billion tonnes · source: Global Carbon Budget (2026) via Our World in Data\n"
            "India · Annual CO₂ emissions · 2005 · 1.2 billion tonnes · source: Global Carbon Budget (2026) via Our World in Data")
    [c] = chunk_sections([sec(text, kind="chart", year=2025)])
    assert c.year == 2005
